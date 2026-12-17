#![recursion_limit = "256"]
#![forbid(unsafe_code)]
//! `vc-manifold` — Single-source-of-truth CLI & Model Context Protocol (MCP) server for `VectorCompiler`.

pub mod certify;
pub mod cli;
pub mod mcp;
pub mod ops;
pub mod resources;
pub mod schema;

pub use cli::{run_cli_with, ManifoldCli, ManifoldCommand};
pub use mcp::{run_mcp_stdio, McpServer, SUPPORTED_PROTOCOLS};
pub use ops::{run_mask_server_stdio, ManifoldConfig, ManifoldEngine, OpError, OpOutcome};
pub use resources::{get_prompt, list_prompts, list_resources, read_resource};
pub use schema::{tool_catalog, ToolAnnotations, ToolDef, CLI_SUBCOMMANDS};
