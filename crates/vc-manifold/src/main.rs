#![forbid(unsafe_code)]

use clap::Parser;
use serde_json::{json, Value};
use tracing_subscriber::EnvFilter;
use vc_manifold::{run_cli_with, ManifoldCli, OpError};

fn fail(error: &Value, status: i32) -> ! {
    eprintln!("{}", json!({"error":error}));
    std::process::exit(status)
}

fn main() -> anyhow::Result<()> {
    let cli = ManifoldCli::try_parse().unwrap_or_else(|err| {
        if err.use_stderr()
            && std::env::args_os()
                .take_while(|a| a != "--")
                .any(|a| a == "--json")
        {
            let detail = json!({
                "code":"invalid_arguments", "message":err.to_string(),
                "hint":"Check the command's --help.", "retryable":false
            });
            fail(&detail, 2);
        }
        err.exit()
    });
    let as_json = cli.json;
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")),
        )
        .init();
    match run_cli_with(cli) {
        Err(e) if as_json => {
            if let Some(op) = e.downcast_ref::<OpError>() {
                fail(&op.diagnostic(), 1);
            }
            let (code, hint) = if e.is::<serde_json::Error>() {
                ("invalid_json", "Pass valid JSON for this argument.")
            } else {
                ("command_failed", "Check inputs and manifold doctor --json.")
            };
            fail(
                &json!({"code":code,"message":e.to_string(),"hint":hint,"retryable":false}),
                1,
            );
        }
        other => other,
    }
}
