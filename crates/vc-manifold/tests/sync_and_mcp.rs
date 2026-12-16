use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{ChildStdin, ChildStdout, Command, Stdio};

use serde_json::{json, Value};
use vc_manifold::{tool_catalog, CLI_SUBCOMMANDS};

fn send_rpc(stdin: &mut ChildStdin, stdout: &mut BufReader<ChildStdout>, req: Value) -> Value {
    writeln!(stdin, "{req}").expect("write req");
    stdin.flush().expect("flush");
    let mut line = String::new();
    stdout.read_line(&mut line).expect("read resp");
    serde_json::from_str(line.trim()).unwrap_or_else(|e| panic!("invalid json-rpc `{line}`: {e}"))
}

fn manifold_bin() -> &'static str {
    env!("CARGO_BIN_EXE_manifold")
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn cli_and_mcp_catalog_stay_in_strict_sync() {
    let tools = tool_catalog();
    assert_eq!(tools.len(), CLI_SUBCOMMANDS.len());
    for (idx, tool) in tools.iter().enumerate() {
        assert!(
            tool.name.starts_with("manifold_"),
            "tool `{}` must use `manifold_` prefix",
            tool.name
        );
        assert_eq!(tool.cli_subcommand, CLI_SUBCOMMANDS[idx]);
        assert!(!tool.description.trim().is_empty());
        assert_eq!(tool.input_schema["type"], "object");
        assert_eq!(tool.input_schema["additionalProperties"], false);
        assert_eq!(tool.output_schema["type"], "object");
    }

    // Verify `manifold tools --json` outputs the exact same catalog.
    let out = Command::new(manifold_bin())
        .args(["tools", "--json"])
        .current_dir(repo_root())
        .output()
        .expect("run manifold tools");
    assert!(out.status.success());
    let cli_tools: Vec<Value> = serde_json::from_slice(&out.stdout).expect("parse tools json");
    assert_eq!(cli_tools.len(), tools.len());
    for (i, t) in tools.iter().enumerate() {
        assert_eq!(cli_tools[i]["name"], t.name);
        assert_eq!(cli_tools[i]["cli_subcommand"], t.cli_subcommand);
    }
}

#[test]
fn mcp_stdio_lifecycle_tools_resources_prompts_and_cli_parity() {
    let root = repo_root();
    let mut child = Command::new(manifold_bin())
        .arg("mcp")
        .current_dir(&root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn manifold mcp");

    let mut stdin = child.stdin.take().expect("stdin");
    let mut stdout = BufReader::new(child.stdout.take().expect("stdout"));

    // 1. Initialize handshake
    let init = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": { "name": "sync-test", "version": "0.1" }
            }
        }),
    );
    assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(init["result"]["serverInfo"]["name"], "manifold");
    assert!(init["result"]["instructions"]
        .as_str()
        .unwrap()
        .contains("manifold_synth"));

    // 2. Notification produces no response (send ping right after and confirm id == 2 arrives cleanly)
    writeln!(
        stdin,
        "{}",
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" })
    )
    .unwrap();
    stdin.flush().unwrap();
    let ping = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }),
    );
    assert_eq!(ping["id"], 2);
    assert_eq!(ping["result"], json!({}));

    // 3. tools/list
    let tlist = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }),
    );
    assert_eq!(tlist["result"]["tools"].as_array().unwrap().len(), 6);

    // 4. resources/list & resources/read
    let rlist = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({ "jsonrpc": "2.0", "id": 4, "method": "resources/list" }),
    );
    assert_eq!(rlist["result"]["resources"].as_array().unwrap().len(), 3);
    let rread = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "resources/read",
            "params": { "uri": "manifold://capabilities/builtin" }
        }),
    );
    assert!(rread["result"]["contents"][0]["text"]
        .as_str()
        .unwrap()
        .contains("popcnt"));

    // 5. prompts/list & prompts/get
    let plist = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({ "jsonrpc": "2.0", "id": 6, "method": "prompts/list" }),
    );
    assert_eq!(plist["result"]["prompts"].as_array().unwrap().len(), 2);
    let pget = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "prompts/get",
            "params": {
                "name": "synthesize_verified_kernel",
                "arguments": { "goal": "hamming distance", "io_examples": "10,12->2; 15,0->4" }
            }
        }),
    );
    assert!(pget["result"]["messages"][0]["content"]["text"]
        .as_str()
        .unwrap()
        .contains("hamming distance"));

    // 6. CLI vs MCP strict structuredContent parity on `synth --link-builtin` (Hamming distance)
    let mcp_synth = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "manifold_synth",
                "arguments": {
                    "io": "10,12->2; 15,0->4; 42,42->0; 255,15->4",
                    "link_builtin": true,
                    "decompile": "rust"
                }
            }
        }),
    );
    assert_eq!(mcp_synth["result"]["isError"], false);
    let mcp_sc = mcp_synth["result"]["structuredContent"].clone();
    assert_eq!(mcp_sc["ok"], true);
    assert!(mcp_sc["decompiled"]
        .as_str()
        .unwrap()
        .contains("std_bits_popcnt"));

    let cli_out = Command::new(manifold_bin())
        .args([
            "synth",
            "--link-builtin",
            "--io",
            "10,12->2; 15,0->4; 42,42->0; 255,15->4",
            "--decompile",
            "rust",
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("run manifold synth --json");
    assert!(cli_out.status.success());
    let cli_sc: Value = serde_json::from_slice(&cli_out.stdout).unwrap();
    assert_eq!(cli_sc, mcp_sc);

    // 7. Chain optimize -> prove_equiv -> run using the synthesized module
    let opt = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "manifold_optimize",
                "arguments": { "ir": mcp_sc["module"].clone(), "decompile": "expr" }
            }
        }),
    );
    assert_eq!(opt["result"]["isError"], false);

    let eq = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "manifold_prove_equiv",
                "arguments": {
                    "spec_ir": mcp_sc["module"].clone(),
                    "cand_ir": opt["result"]["structuredContent"]["module"].clone(),
                    "link_builtin": true
                }
            }
        }),
    );
    assert_eq!(eq["result"]["isError"], false);
    assert_eq!(eq["result"]["structuredContent"]["equivalent"], true);

    let run = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "manifold_run",
                "arguments": {
                    "ir": mcp_sc["module"].clone(),
                    "args": [15, 240],
                    "expect": 8,
                    "link_builtin": true
                }
            }
        }),
    );
    assert_eq!(run["result"]["isError"], false);
    assert_eq!(run["result"]["structuredContent"]["result_i32"], 8);

    // 8. Reject unexpected parameter with actionable `isError: true` recovery message
    let bad = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "manifold_run",
                "arguments": { "args": [1], "bogus_field": true }
            }
        }),
    );
    assert_eq!(bad["result"]["isError"], true);
    let err_txt = bad["result"]["content"][0]["text"].as_str().unwrap();
    assert!(err_txt.contains("unexpected parameter `bogus_field`"));
    assert!(err_txt.contains("Allowed parameters:"));

    drop(stdin);
    let status = child.wait().expect("wait manifold mcp");
    assert!(status.success());
}
