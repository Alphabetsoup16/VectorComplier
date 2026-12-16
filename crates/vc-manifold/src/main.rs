#![forbid(unsafe_code)]

use anyhow::Result;
use clap::Parser;
use tracing_subscriber::EnvFilter;
use vc_manifold::{run_cli_with, ManifoldCli};

fn main() -> Result<()> {
    let cli = ManifoldCli::parse();
    // In MCP and mask-server stdio modes, stdout MUST remain reserved exclusively for JSON-RPC 2.0
    // / NDJSON lines; suppress noisy info logs across all subcommands and keep diagnostics on stderr.
    let _ = &cli;
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")),
        )
        .init();

    run_cli_with(cli)
}
