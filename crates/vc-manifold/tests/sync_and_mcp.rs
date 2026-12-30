use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{ChildStdin, ChildStdout, Command, Stdio};

use base64::{engine::general_purpose::STANDARD as BASE64_STD, Engine as _};
use serde_json::{json, Value};
use vc_manifold::{
    serve_latent_stream, tool_catalog, ManifoldConfig, ManifoldEngine, CLI_SUBCOMMANDS,
    LATENT_BIN_PROTOCOL,
};

#[allow(clippy::expect_used, clippy::needless_pass_by_value)]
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
    assert_eq!(tools.len(), 7);
    assert_eq!(tools.len(), CLI_SUBCOMMANDS.len());
    for (idx, tool) in tools.iter().enumerate() {
        assert!(
            tool.name.starts_with("manifold_"),
            "tool `{}` must use `manifold_` prefix",
            tool.name
        );
        assert_eq!(tool.cli_subcommand, CLI_SUBCOMMANDS[idx]);
        assert!(!tool.description.trim().is_empty(), "empty description");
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
    let prov = &init["result"]["serverInfo"]["provenance"];
    assert_eq!(prov["backend"], "rust_manifold_mcp");
    assert_eq!(prov["llm_exec_head_loaded"], false);
    assert!(prov["llm_exec_head_file"].is_null());
    assert!(prov["llm_exec_head_revision"].is_null());
    assert!(prov["llm_exec_head_sha256"].is_null());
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
    assert_eq!(tlist["result"]["tools"].as_array().unwrap().len(), 7);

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

    // 7. Chain superopt -> verify -> decompile -> run using the synthesized module
    let opt = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "manifold_superopt",
                "arguments": {
                    "ir": mcp_sc["module"].clone(),
                    "prove": false,
                    "decompile": "expr"
                }
            }
        }),
    );
    assert_eq!(opt["result"]["isError"], false);
    assert!(opt["result"]["structuredContent"]["decompiled"].is_string());

    let eq = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "manifold_verify",
                "arguments": {
                    "spec_ir": mcp_sc["module"].clone(),
                    "cand_ir": opt["result"]["structuredContent"]["module"].clone(),
                    "link_builtin": true
                }
            }
        }),
    );
    assert_eq!(eq["result"]["isError"], false);
    assert_eq!(eq["result"]["structuredContent"]["ok"], true);
    assert_eq!(eq["result"]["structuredContent"]["mode"], "equivalence");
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

    // 7b. manifold_run with trace + memory/superopt/mask/link mine checks
    let run_tr = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 110,
            "method": "tools/call",
            "params": {
                "name": "manifold_run",
                "arguments": {
                    "ir": mcp_sc["module"].clone(),
                    "args": [15, 240],
                    "link_builtin": true,
                    "trace": true
                }
            }
        }),
    );
    assert_eq!(run_tr["result"]["isError"], false);
    assert!(
        !run_tr["result"]["structuredContent"]["trace"]
            .as_array()
            .unwrap()
            .is_empty(),
        "trace should be non-empty"
    );

    // 7c. manifold_superopt on bloated Wasm + Z3 proof + CLI parity
    let bloated_wasm_path = std::env::temp_dir().join("manifold_sync_bloated.wasm");
    let bloated_mod = vc_ir::Module {
        program_ir_version: vc_ir::PROGRAM_IR_VERSION,
        export_name: "run".into(),
        imports: vec![],
        memory_pages: None,
        helpers: vec![],
        func: vc_ir::Func {
            sig: vc_ir::FuncSig {
                params: vec![vc_ir::ValType::I32, vc_ir::ValType::I32],
                results: vec![vc_ir::ValType::I32],
            },
            locals: vec![],
            body: vec![
                vc_ir::Instr::LocalGet { index: 0 },
                vc_ir::Instr::LocalGet { index: 1 },
                vc_ir::Instr::I32Or,
                vc_ir::Instr::LocalGet { index: 0 },
                vc_ir::Instr::LocalGet { index: 1 },
                vc_ir::Instr::I32And,
                vc_ir::Instr::I32Add,
                vc_ir::Instr::Return,
            ],
        },
    };
    let bloated_wasm = vc_lower_wasm::lower_module(&bloated_mod).expect("lower bloated wasm");
    std::fs::write(&bloated_wasm_path, &bloated_wasm).expect("write temp wasm");

    let sup_mcp = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 111,
            "method": "tools/call",
            "params": {
                "name": "manifold_superopt",
                "arguments": {
                    "wasm_path": bloated_wasm_path.to_string_lossy(),
                    "args": [11, 31],
                    "prove": true
                }
            }
        }),
    );
    assert_eq!(sup_mcp["result"]["isError"], false);
    let sup_sc = &sup_mcp["result"]["structuredContent"];
    assert_eq!(sup_sc["lifted_from_wasm"], true);
    assert!(sup_sc["opt_instrs"].as_u64().unwrap() < sup_sc["orig_instrs"].as_u64().unwrap());
    assert_eq!(sup_sc["formal_equivalent"], true);

    let sup_cli_out = Command::new(manifold_bin())
        .args([
            "--json",
            "superopt",
            "--wasm",
            &bloated_wasm_path.to_string_lossy(),
            "--args",
            "11,31",
        ])
        .current_dir(&root)
        .output()
        .expect("run manifold superopt");
    assert!(sup_cli_out.status.success());
    let sup_cli_sc: Value =
        serde_json::from_slice(&sup_cli_out.stdout).expect("parse superopt cli");
    assert_eq!(&sup_cli_sc, sup_sc);
    let _ = std::fs::remove_file(&bloated_wasm_path);

    // 7d. manifold_mask parity (typed_wasm + i32_core)
    let mask_mcp = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 112,
            "method": "tools/call",
            "params": {
                "name": "manifold_mask",
                "arguments": {
                    "mode": "typed_wasm",
                    "num_params": 2,
                    "allow_memory": true,
                    "prefix_tokens": []
                }
            }
        }),
    );
    assert_eq!(mask_mcp["result"]["isError"], false);
    let mask_cli_out = Command::new(manifold_bin())
        .args([
            "--json",
            "mask",
            "--mode",
            "typed-wasm",
            "--num-params",
            "2",
            "--allow-memory",
        ])
        .current_dir(&root)
        .output()
        .expect("run manifold mask");
    assert!(mask_cli_out.status.success());
    let mask_cli_sc: Value = serde_json::from_slice(&mask_cli_out.stdout).expect("parse mask cli");
    assert_eq!(mask_cli_sc, mask_mcp["result"]["structuredContent"]);

    // 7e. manifold_link action=mine across two shared add fixtures
    let mine_mcp = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 113,
            "method": "tools/call",
            "params": {
                "name": "manifold_link",
                "arguments": {
                    "action": "mine",
                    "ir_paths": [
                        "benchmarks/programs/add.vcir",
                        "benchmarks/programs/add.vcir"
                    ]
                }
            }
        }),
    );
    assert_eq!(mine_mcp["result"]["isError"], false);
    assert!(
        !mine_mcp["result"]["structuredContent"]["mined"]
            .as_array()
            .unwrap()
            .is_empty(),
        "mined should be non-empty"
    );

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

#[test]
fn manifold_mask_server_ndjson_valid_rollout() {
    let root = repo_root();
    let mut child = Command::new(manifold_bin())
        .arg("mask-server")
        .current_dir(&root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn manifold mask-server");

    let mut stdin = child.stdin.take().expect("stdin");
    let mut stdout = BufReader::new(child.stdout.take().expect("stdout"));

    let vocab = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({ "op": "vocab", "mode": "i32_core", "num_params": 2 }),
    );
    assert_eq!(vocab["ok"], true);
    assert_eq!(vocab["vocab_size"], vc_ir::tokens::VOCAB_SIZE);

    let vocab_imp = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "op": "vocab",
            "mode": "i32_core",
            "num_params": 2,
            "imports": [{ "module": "std.bits", "name": "popcnt", "params": 1 }]
        }),
    );
    assert_eq!(vocab_imp["ok"], true);
    assert_eq!(vocab_imp["vocab_size"], vc_ir::tokens::VOCAB_SIZE + 1);
    let imp_names = vocab_imp["vocab"].as_array().unwrap();
    assert_eq!(imp_names.len(), vc_ir::tokens::VOCAB_SIZE + 1);
    assert_eq!(
        imp_names[vc_ir::tokens::VOCAB_SIZE],
        "call_import:std.bits::popcnt"
    );

    // Deterministic rollout picking the first allowed token step by step until Return
    let mut prefix: Vec<usize> = Vec::new();
    for _ in 0..16 {
        let resp = send_rpc(
            &mut stdin,
            &mut stdout,
            json!({
                "op": "mask",
                "mode": "i32_core",
                "num_params": 2,
                "max_body_tokens": 8,
                "prefix_tokens": prefix,
                "decode": true
            }),
        );
        assert_eq!(resp["ok"], true);
        if resp["finished"] == true {
            assert!(resp["module"].is_object());
            break;
        }
        let valid = resp["valid_token_ids"].as_array().unwrap();
        assert!(!valid.is_empty(), "valid_token_ids should be non-empty");
        prefix.push(valid[0].as_u64().unwrap() as usize);
    }

    // Compact named token stream + Splash llguidance JSON Schema + typed i64 decode
    let compact_i64 = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "op": "mask",
            "mode": "typed_wasm",
            "param_types": ["i64", "i64"],
            "result_type": "i64",
            "max_control_depth": 0,
            "emit_json_schema": true,
            "prefix_names": ["local_get_0", "local_get_1", "i64_add", "return"],
            "decode": true
        }),
    );
    assert_eq!(compact_i64["ok"], true);
    assert_eq!(compact_i64["finished"], true);
    assert_eq!(compact_i64["json_schema"]["json_schema"]["strict"], true);
    assert_eq!(
        compact_i64["module"]["func"]["sig"]["results"],
        json!(["i64"])
    );

    drop(stdin);
    let status = child.wait().expect("wait mask-server");
    assert!(status.success());
}

#[test]
fn cli_batch_cases_and_candidate_ir_parity() {
    let tmp = std::env::temp_dir().join(format!("vc-manifold-cli-parity-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("create temp dir");
    let ir_path = tmp.join("add.vcir");
    let cand_path = tmp.join("cand.vcir");
    let ir = json!({
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "return"}
            ]
        }
    });
    std::fs::write(&ir_path, serde_json::to_vec_pretty(&ir).unwrap()).unwrap();
    std::fs::write(&cand_path, serde_json::to_vec_pretty(&ir).unwrap()).unwrap();

    let run_out = Command::new(manifold_bin())
        .args([
            "--json",
            "run",
            "--ir",
            ir_path.to_str().unwrap(),
            "--cases-json",
            r#"[{"args":[1,2],"expect_i32":3},{"args":[40,2],"expect_i32":42}]"#,
        ])
        .output()
        .expect("run manifold run --cases-json");
    assert!(
        run_out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let run_json: Value = serde_json::from_slice(&run_out.stdout).expect("parse batch run json");
    assert_eq!(run_json["cases_passed"], 2);
    assert_eq!(run_json["cases_total"], 2);

    let synth_out = Command::new(manifold_bin())
        .args([
            "--json",
            "synth",
            "--io",
            "1,2->3; 40,2->42",
            "--candidate-ir",
            cand_path.to_str().unwrap(),
            "--ref-ir",
            ir_path.to_str().unwrap(),
        ])
        .output()
        .expect("run manifold synth --candidate-ir");
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        synth_out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&synth_out.stderr)
    );
    let synth_json: Value =
        serde_json::from_slice(&synth_out.stdout).expect("parse candidate synth json");
    assert_eq!(synth_json["link_strategy"], "candidate_ir");
    assert_eq!(synth_json["formal_equivalent"], true);
}

#[test]
fn failed_synth_never_emits_signed_receipt() {
    let tmp = std::env::temp_dir().join(format!("vc-fail-closed-receipt-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("create temp dir");
    let receipt_path = tmp.join("should_not_exist.vcreceipt.json");
    let key_path = tmp.join("receipt.key");
    std::fs::write(&key_path, "0123456789abcdef0123456789abcdef\n").expect("write key");

    // Deliberately contradictory I/O constraints (0 -> 1 AND 0 -> 2) cannot succeed.
    let out = Command::new(manifold_bin())
        .env("VECTORC_RECEIPT_KEY_FILE", &key_path)
        .args([
            "synth",
            "--io",
            "0->1; 0->2",
            "--max-iters",
            "2",
            "--pop-size",
            "16",
            "--receipt-out",
            receipt_path.to_str().unwrap(),
        ])
        .output()
        .expect("run failing manifold synth");
    let existed = receipt_path.exists();
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(!out.status.success(), "contradictory synth must fail");
    assert!(
        !existed,
        "fail-closed policy: failed synthesis must NOT write `.vcreceipt.json`"
    );
}

#[test]
fn cli_and_mcp_link_compose_builds_verified_multi_function_wasm_and_receipt() {
    let root = repo_root();
    let tmp = std::env::temp_dir().join(format!("vc-compose-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create temp dir");

    let dag_path = tmp.join("dag.json");
    let wasm_path = tmp.join("composed.wasm");
    let receipt_path = tmp.join("composed.vcreceipt.json");
    let key_path = tmp.join("receipt.key");
    let key_hex = "0123456789abcdef0123456789abcdef";
    std::fs::write(&key_path, format!("{key_hex}\n")).expect("write key");

    let dag = json!({
        "export_name": "run",
        "stages": [
            {
                "name": "s0_double",
                "io": "0->0; 1->2; -3->-6; 10->20",
                "depends_on": []
            },
            {
                "name": "s1_add5",
                "io": "0->5; 2->7; -6->-1; 20->25",
                "depends_on": ["s0_double"]
            },
            {
                "name": "s2_xor3",
                "io": "5->6; 7->4; -1->-4; 25->26",
                "depends_on": ["s1_add5"]
            },
            {
                "name": "s3_clamp_nonneg",
                "io": "0->0; 6->6; -4->0; 26->26",
                "depends_on": ["s2_xor3"]
            }
        ],
        "end_to_end_cases": [
            [[0], 6],
            [[1], 4],
            [[-3], 0],
            [[10], 26]
        ]
    });
    std::fs::write(&dag_path, serde_json::to_vec_pretty(&dag).unwrap()).expect("write dag.json");

    // 1. CLI `manifold --json link compose`
    let cli_out = Command::new(manifold_bin())
        .current_dir(&root)
        .env("VECTORC_RECEIPT_KEY_FILE", &key_path)
        .args([
            "--json",
            "link",
            "compose",
            "--dag",
            dag_path.to_str().unwrap(),
            "--output-wasm",
            wasm_path.to_str().unwrap(),
            "--receipt-out",
            receipt_path.to_str().unwrap(),
        ])
        .output()
        .expect("run manifold link compose");
    assert!(
        cli_out.status.success(),
        "cli link compose failed: stderr={}",
        String::from_utf8_lossy(&cli_out.stderr)
    );
    let cli_json: Value = serde_json::from_slice(&cli_out.stdout).expect("parse compose cli json");
    assert_eq!(cli_json["ok"], true);
    assert_eq!(cli_json["action"], "compose");
    assert_eq!(
        cli_json["topo_order"],
        json!(["s0_double", "s1_add5", "s2_xor3", "s3_clamp_nonneg"])
    );
    assert_eq!(cli_json["e2e_passed"], 4);
    assert_eq!(cli_json["e2e_total"], 4);
    assert_eq!(cli_json["all_stages_z3_proven"], false);
    assert_eq!(
        cli_json["module"]["helpers"]
            .as_array()
            .expect("helpers array")
            .len(),
        4
    );

    // Verify signed receipt against Wasm and ensure 1-byte tamper fails closed.
    let mut wasm_bytes = std::fs::read(&wasm_path).expect("read composed wasm");
    assert!(wasm_bytes.starts_with(b"\0asm"));
    let receipt =
        vc_verify::VerificationReceipt::load_json(&receipt_path).expect("load receipt json");
    receipt
        .verify(key_hex.as_bytes(), Some(&wasm_bytes))
        .expect("receipt verifies composed wasm");
    if let Some(last) = wasm_bytes.last_mut() {
        *last ^= 0x01;
    }
    assert!(
        receipt
            .verify(key_hex.as_bytes(), Some(&wasm_bytes))
            .is_err(),
        "tampered wasm must fail receipt verification"
    );

    // 2. MCP `manifold_link` (`action="compose"`) + cycle rejection
    let mut child = Command::new(manifold_bin())
        .arg("mcp")
        .current_dir(&root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn manifold mcp");
    let mut stdin = child.stdin.take().expect("mcp stdin");
    let mut stdout = BufReader::new(child.stdout.take().expect("mcp stdout"));
    let init = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": { "name": "compose-test", "version": "0.1.0" }
            }
        }),
    );
    assert!(init.get("result").is_some(), "init={init}");

    let mcp_ok = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "manifold_link",
                "arguments": { "action": "compose", "dag": dag }
            }
        }),
    );
    assert_eq!(mcp_ok["result"]["isError"], false);
    assert_eq!(
        mcp_ok["result"]["structuredContent"]["topo_order"],
        cli_json["topo_order"]
    );
    assert_eq!(
        mcp_ok["result"]["structuredContent"]["e2e_passed"],
        cli_json["e2e_passed"]
    );

    let mcp_cycle = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "manifold_link",
                "arguments": {
                    "action": "compose",
                    "dag": {
                        "stages": [
                            {"name": "a", "io": "0->0", "depends_on": ["b"]},
                            {"name": "b", "io": "0->0", "depends_on": ["a"]}
                        ]
                    }
                }
            }
        }),
    );
    assert_eq!(mcp_cycle["result"]["isError"], true);

    // 3. Compact mode on `manifold_synth`, `manifold_link compose`, and `manifold_superopt`
    let mcp_synth_compact = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "manifold_synth",
                "arguments": { "io": "1,2->3; 40,2->42", "compact": true }
            }
        }),
    );
    assert_eq!(mcp_synth_compact["result"]["isError"], false);
    assert!(mcp_synth_compact["result"]["structuredContent"]["module"].is_null());
    assert!(
        mcp_synth_compact["result"]["structuredContent"]["ir_sha256"]
            .as_str()
            .is_some_and(|s| s.len() == 64),
        "compact synth must include 64-hex `ir_sha256`"
    );

    let mcp_compose_compact = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "manifold_link",
                "arguments": { "action": "compose", "dag": dag, "compact": true }
            }
        }),
    );
    assert_eq!(mcp_compose_compact["result"]["isError"], false);
    assert!(mcp_compose_compact["result"]["structuredContent"]["module"].is_null());
    assert_eq!(
        mcp_compose_compact["result"]["structuredContent"]["e2e_passed"],
        4
    );

    // 4. CAFT++ complementary search via CLI & MCP parity
    let comp_cli = Command::new(manifold_bin())
        .args([
            "link",
            "search",
            "--query",
            "count set bits popcnt and compute integer square root isqrt",
            "--top",
            "2",
            "--complementary",
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("run complementary link search");
    assert!(comp_cli.status.success());
    let comp_json: Value = serde_json::from_slice(&comp_cli.stdout).unwrap();
    let names: Vec<&str> = comp_json["matches"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["name"].as_str())
        .collect();
    assert_eq!(names.len(), 2);
    assert!(names.contains(&"popcnt"), "missing popcnt in {names:?}");
    assert!(names.contains(&"isqrt"), "missing isqrt in {names:?}");

    drop(stdin);
    assert!(child.wait().expect("wait mcp").success());
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn shorthand_token_ir_and_unified_superopt_certify_wasm() {
    let root = repo_root();
    let tmp = std::env::temp_dir().join(format!("vc-shorthand-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir tmp");

    // 1. CLI shorthand candidate_tokens + compact
    let synth_cli = Command::new(manifold_bin())
        .args([
            "--json",
            "synth",
            "--io",
            "1,2->3; 40,2->42; -5,5->0",
            "--candidate-tokens",
            "arg0 arg1 add ret",
            "--compact",
        ])
        .current_dir(&root)
        .output()
        .expect("run manifold synth shorthand");
    assert!(synth_cli.status.success(), "{:?}", synth_cli.stderr);
    let synth_val: Value = serde_json::from_slice(&synth_cli.stdout).expect("parse synth json");
    assert_eq!(synth_val["ok"], true);
    assert_eq!(synth_val["link_strategy"], "candidate_ir");

    // 2. CLI `run --ir-tokens`
    let run_cli = Command::new(manifold_bin())
        .args([
            "--json",
            "run",
            "--ir-tokens",
            "arg0 0 + arg1 add ret",
            "--args",
            "40,2",
        ])
        .current_dir(&root)
        .output()
        .expect("run manifold run ir-tokens");
    assert!(run_cli.status.success(), "{:?}", run_cli.stderr);
    let run_val: Value = serde_json::from_slice(&run_cli.stdout).expect("parse run json");
    assert_eq!(run_val["result_i32"], 42);

    // 3. Emit a valid `.wasm` via `superopt --ir-tokens --output-wasm` then certify via `--all-exports`
    let wasm_path = tmp.join("kernel.wasm");
    let emit_cli = Command::new(manifold_bin())
        .args([
            "--json",
            "superopt",
            "--ir-tokens",
            "arg0 0 + arg1 add ret",
            "--num-params",
            "2",
            "--output-wasm",
            wasm_path.to_str().expect("utf8 path"),
        ])
        .current_dir(&root)
        .output()
        .expect("superopt ir-tokens");
    assert!(emit_cli.status.success(), "{:?}", emit_cli.stderr);
    let emit_val: Value = serde_json::from_slice(&emit_cli.stdout).expect("parse emit json");
    assert_eq!(emit_val["changed"], true);
    assert_eq!(emit_val["formal_equivalent"], true);

    let out_dir = tmp.join("certified");
    let cert_cli = Command::new(manifold_bin())
        .args([
            "--json",
            "superopt",
            "--wasm",
            wasm_path.to_str().expect("utf8 path"),
            "--all-exports",
            "--out-dir",
            out_dir.to_str().expect("utf8 path"),
        ])
        .current_dir(&root)
        .output()
        .expect("superopt certify all-exports");
    assert!(cert_cli.status.success(), "{:?}", cert_cli.stderr);
    let cert_val: Value = serde_json::from_slice(&cert_cli.stdout).expect("parse cert json");
    assert_eq!(cert_val["ok"], true);
    assert_eq!(cert_val["certify_summary"]["certified"], 1);
    assert!(out_dir.join("run.wasm").is_file());
    assert!(out_dir.join("run.vcir").is_file());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn manifold_superopt_certify_and_verify_receipt_with_wasm_decompile() {
    let tmp = std::env::temp_dir().join(format!("vc-manifold-certify-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create temp dir");

    let key_path = tmp.join("receipt.key");
    std::fs::write(&key_path, "0123456789abcdef0123456789abcdef\n").expect("write key");

    let f64_mod = vc_ir::Module {
        program_ir_version: vc_ir::PROGRAM_IR_VERSION,
        export_name: "f64_soft_clip".into(),
        imports: vec![],
        memory_pages: None,
        helpers: vec![],
        func: vc_ir::Func {
            sig: vc_ir::FuncSig {
                params: vec![vc_ir::ValType::F64],
                results: vec![vc_ir::ValType::F64],
            },
            locals: vec![],
            body: vec![
                vc_ir::Instr::LocalGet { index: 0 },
                vc_ir::Instr::LocalGet { index: 0 },
                vc_ir::Instr::F64Abs,
                vc_ir::Instr::F64Neg,
                vc_ir::Instr::F64Neg,
                vc_ir::Instr::F64Const { value: 1.0 },
                vc_ir::Instr::F64Add,
                vc_ir::Instr::F64Div,
                vc_ir::Instr::Return,
            ],
        },
    };
    let f64_wasm_in = tmp.join("f64_soft_clip_in.wasm");
    let f64_wasm_bytes = vc_lower_wasm::lower_module(&f64_mod).expect("lower f64 mod");
    std::fs::write(&f64_wasm_in, &f64_wasm_bytes).expect("write f64 wasm");

    let out_dir = tmp.join("certified");
    let cert_out = Command::new(manifold_bin())
        .env("VECTORC_RECEIPT_KEY_FILE", &key_path)
        .args([
            "--json",
            "superopt",
            "--wasm",
            f64_wasm_in.to_str().unwrap(),
            "--all-exports",
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--solver",
            "z3",
            "--receipts",
        ])
        .output()
        .expect("run manifold superopt certify");
    assert!(
        cert_out.status.success(),
        "superopt certify failed: stderr={}",
        String::from_utf8_lossy(&cert_out.stderr)
    );
    let report: Value = serde_json::from_slice(&cert_out.stdout).expect("parse superopt json");
    assert_eq!(report["ok"], true);
    assert_eq!(report["certify_summary"]["certified"], 1);
    assert_eq!(report["certify_summary"]["formal_proven"], 1);

    let cert_wasm = out_dir.join("f64_soft_clip.wasm");
    let cert_receipt = out_dir.join("f64_soft_clip.vcreceipt.json");
    assert!(cert_wasm.is_file());
    assert!(cert_receipt.is_file());

    let verify_ok = Command::new(manifold_bin())
        .args([
            "--json",
            "verify",
            "--receipt",
            cert_receipt.to_str().unwrap(),
            "--wasm",
            cert_wasm.to_str().unwrap(),
            "--key-file",
            key_path.to_str().unwrap(),
        ])
        .output()
        .expect("run manifold verify --receipt");
    assert!(
        verify_ok.status.success(),
        "verify failed: stderr={}",
        String::from_utf8_lossy(&verify_ok.stderr)
    );
    let ver_json: Value = serde_json::from_slice(&verify_ok.stdout).expect("parse verify json");
    assert_eq!(ver_json["ok"], true);
    assert_eq!(ver_json["mode"], "receipt");

    // Verify `manifold decompile --wasm` lifts and renders `.wasm` cleanly.
    let dec_out = Command::new(manifold_bin())
        .args([
            "--json",
            "decompile",
            "--wasm",
            cert_wasm.to_str().unwrap(),
            "--lang",
            "rust",
        ])
        .output()
        .expect("run manifold decompile --wasm");
    assert!(dec_out.status.success());
    let dec_json: Value = serde_json::from_slice(&dec_out.stdout).expect("parse decompile json");
    assert_eq!(dec_json["ok"], true);
    assert!(dec_json["code"]
        .as_str()
        .unwrap()
        .contains("fn f64_soft_clip"));

    // Tamper 1 byte in certified wasm -> verify must fail closed.
    let mut tampered = std::fs::read(&cert_wasm).expect("read certified wasm");
    if let Some(last) = tampered.last_mut() {
        *last ^= 0x01;
    }
    let tampered_wasm = tmp.join("tampered.wasm");
    std::fs::write(&tampered_wasm, &tampered).expect("write tampered wasm");
    let verify_bad = Command::new(manifold_bin())
        .args([
            "verify",
            "--receipt",
            cert_receipt.to_str().unwrap(),
            "--wasm",
            tampered_wasm.to_str().unwrap(),
            "--key-file",
            key_path.to_str().unwrap(),
        ])
        .output()
        .expect("run manifold verify on tampered wasm");
    assert!(!verify_bad.status.success());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn manifold_synth_supports_typed_i64_f32_and_memory_i32() {
    let eng = vc_manifold::ManifoldEngine::new(vc_manifold::ManifoldConfig::default());

    // 1. Typed i64 addition synthesis via TypedSpecEncoder + TypedLatentDecoder (+ Z3 QF_BV proof)
    let ref_i64 = json!({
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i64", "i64"], "results": ["i64"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i64_add"},
                {"op": "return"}
            ]
        }
    });
    let res_i64 = eng
        .execute(
            "manifold_synth",
            json!({
                "typed_cases": [
                    {"args": [{"type": "i64", "value": 1_000_000_000_000i64}, {"type": "i64", "value": 7}], "expect": {"type": "i64", "value": 1_000_000_000_007i64}},
                    {"args": [{"type": "i64", "value": -42}, {"type": "i64", "value": 42}], "expect": {"type": "i64", "value": 0}},
                    {"args": [{"type": "i64", "value": 123_456_789}, {"type": "i64", "value": -9}], "expect": {"type": "i64", "value": 123_456_780}}
                ],
                "ref_ir": ref_i64,
                "solver": "z3",
                "pop_size": 16,
                "max_iters": 4
            }),
        )
        .expect("typed i64 synth");
    assert_eq!(res_i64.structured["ok"], true);
    assert_eq!(res_i64.structured["cases_passed"], 3);
    assert_eq!(res_i64.structured["formal_equivalent"], true);

    // 2. Typed f32 multiplication/addition synthesis via TypedSpecEncoder + TypedLatentDecoder (+ Z3 QF_FPBV proof)
    let ref_f32 = json!({
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["f32", "f32"], "results": ["f32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "f32_mul"},
                {"op": "return"}
            ]
        }
    });
    let res_f32 = eng
        .execute(
            "manifold_synth",
            json!({
                "typed_cases": [
                    {"args": [{"type": "f32", "value": 2.0}, {"type": "f32", "value": 3.5}], "expect": {"type": "f32", "value": 7.0}},
                    {"args": [{"type": "f32", "value": -1.5}, {"type": "f32", "value": 4.0}], "expect": {"type": "f32", "value": -6.0}},
                    {"args": [{"type": "f32", "value": 0.5}, {"type": "f32", "value": 0.5}], "expect": {"type": "f32", "value": 0.25}}
                ],
                "ref_ir": ref_f32,
                "solver": "z3",
                "pop_size": 24,
                "max_iters": 6
            }),
        )
        .expect("typed f32 synth");
    assert_eq!(res_f32.structured["ok"], true);
    assert_eq!(res_f32.structured["cases_passed"], 3);
    assert_eq!(res_f32.structured["formal_equivalent"], true);

    // 3. Linear-memory i32 store/load synthesis (`memory_pages: 1`, `memory_hex`)
    let mem_cand = json!({
        "program_ir_version": 2,
        "export_name": "run",
        "memory_pages": 1,
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "i32_const", "value": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 4},
                {"op": "i32_add"},
                {"op": "i32_store", "offset": 0},
                {"op": "i32_const", "value": 0},
                {"op": "i32_load", "offset": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "return"}
            ]
        }
    });
    let res_mem = eng
        .execute(
            "manifold_synth",
            json!({
                "typed_cases": [
                    {"args": [{"type": "i32", "value": 10}, {"type": "i32", "value": 3}], "expect": {"type": "i32", "value": 17}, "memory_hex": "0000000000000000"},
                    {"args": [{"type": "i32", "value": -4}, {"type": "i32", "value": 2}], "expect": {"type": "i32", "value": 2}, "memory_hex": "0000000000000000"}
                ],
                "memory_pages": 1,
                "candidate_ir": mem_cand
            }),
        )
        .expect("typed memory_i32 synth");
    assert_eq!(res_mem.structured["ok"], true);
    assert_eq!(res_mem.structured["cases_passed"], 2);
}

#[test]
fn manifold_synth_typed_multiop_cross_type_widening_pure_neural() {
    let eng = vc_manifold::ManifoldEngine::new(vc_manifold::ManifoldConfig::default());
    // Cross-type `(i32, i32) -> i64` widening sum (`(a as i64) + (b as i64)`):
    // Tier-0 cannot synthesize `i64_extend_i32_s`, so this exercises pure neural `typed_wasm`
    // decoding + Wasmtime verification + 64-bit overflow-free execution on large inputs.
    let res = eng
        .execute(
            "manifold_synth",
            json!({
                "typed_cases": [
                    {"args": [{"type": "i32", "value": -13}, {"type": "i32", "value": 1}], "expect": {"type": "i64", "value": -12}},
                    {"args": [{"type": "i32", "value": -1}, {"type": "i32", "value": 2}], "expect": {"type": "i64", "value": 1}},
                    {"args": [{"type": "i32", "value": 0}, {"type": "i32", "value": 4}], "expect": {"type": "i64", "value": 4}},
                    {"args": [{"type": "i32", "value": 2_000_000_000}, {"type": "i32", "value": 1_000_000_000}], "expect": {"type": "i64", "value": 3_000_000_000i64}},
                    {"args": [{"type": "i32", "value": 2}, {"type": "i32", "value": 16}], "expect": {"type": "i64", "value": 18}},
                    {"args": [{"type": "i32", "value": 4}, {"type": "i32", "value": 42}], "expect": {"type": "i64", "value": 46}}
                ],
                "param_types": ["i32", "i32"],
                "result_type": "i64",
                "solver": "z3",
                "smc_particles": 24,
                "pop_size": 32,
                "max_iters": 10,
                "seed": 42
            }),
        )
        .expect("cross-type widening synth");
    assert_eq!(res.structured["ok"], true);
    assert!(
        matches!(
            res.structured["link_strategy"].as_str(),
            Some("typed_wasm" | "typed_root_lts")
        ),
        "unexpected pure-neural link_strategy: {:?}",
        res.structured["link_strategy"]
    );
    assert_eq!(res.structured["cases_passed"], 6);

    let mod_ir = res.structured["module"].clone();
    let run_res = eng
        .execute(
            "manifold_run",
            json!({
                "ir": mod_ir,
                "typed_args": [
                    {"type": "i32", "value": 2_000_000_000},
                    {"type": "i32", "value": 2_000_000_000}
                ]
            }),
        )
        .expect("run synthesized i64 module on overflowing i32 sum");
    assert_eq!(run_res.structured["ok"], true);
    assert_eq!(
        run_res.structured["result_scalar"],
        json!({"type": "i64", "value": 4_000_000_000i64})
    );
}

#[test]
fn manifold_synth_typed_cegis_and_structural_repair() {
    let eng = vc_manifold::ManifoldEngine::new(vc_manifold::ManifoldConfig::default());
    // Buggy candidate `(a - b) as i64` matches small non-overflowing `typed_cases`,
    // so Round 1 must catch a Z3 overflow counterexample against `ref_ir` and Round 2+
    // must structurally repair it into `(a as i64) - (b as i64)` with formal equivalence.
    let buggy_cand = json!({
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i64"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_sub"},
                {"op": "i64_extend_i32_s"},
                {"op": "return"}
            ]
        }
    });
    let ref_ir = json!({
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i64"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "i64_extend_i32_s"},
                {"op": "local_get", "index": 1},
                {"op": "i64_extend_i32_s"},
                {"op": "i64_sub"},
                {"op": "return"}
            ]
        }
    });
    let res = eng
        .execute(
            "manifold_synth",
            json!({
                "typed_cases": [
                    {"args": [{"type": "i32", "value": 10}, {"type": "i32", "value": 3}], "expect": {"type": "i64", "value": 7}},
                    {"args": [{"type": "i32", "value": -5}, {"type": "i32", "value": 4}], "expect": {"type": "i64", "value": -9}},
                    {"args": [{"type": "i32", "value": 0}, {"type": "i32", "value": 0}], "expect": {"type": "i64", "value": 0}}
                ],
                "param_types": ["i32", "i32"],
                "result_type": "i64",
                "candidate_ir": buggy_cand,
                "ref_ir": ref_ir,
                "solver": "z3"
            }),
        )
        .expect("typed cegis + structural repair synth");
    assert_eq!(res.structured["ok"], true);
    assert_eq!(res.structured["formal_equivalent"], true);
    assert!(
        res.structured["cegis_rounds"].as_u64().unwrap_or(0) >= 2,
        "expected CEGIS loop >= 2 rounds, got {}",
        res.structured["cegis_rounds"]
    );
    assert_eq!(res.structured["link_strategy"], "typed_repair");
}

#[test]
fn manifold_synth_typed_arbitrary_f32_constants() {
    let eng = vc_manifold::ManifoldEngine::new(vc_manifold::ManifoldConfig::default());
    let res = eng
        .execute(
            "manifold_synth",
            json!({
                "typed_cases": [
                    {"args": [{"type": "f32", "value": 0.0}], "expect": {"type": "f32", "value": 1.25}},
                    {"args": [{"type": "f32", "value": 1.0}], "expect": {"type": "f32", "value": 1.6}},
                    {"args": [{"type": "f32", "value": 2.0}], "expect": {"type": "f32", "value": 1.95}},
                    {"args": [{"type": "f32", "value": -2.0}], "expect": {"type": "f32", "value": 0.55}},
                    {"args": [{"type": "f32", "value": 4.0}], "expect": {"type": "f32", "value": 2.65}}
                ],
                "param_types": ["f32"],
                "result_type": "f32",
                "max_iters": 4,
                "pop_size": 24,
                "smc_particles": 16,
                "seed": 42
            }),
        )
        .expect("arbitrary f32 affine constant synth");
    assert_eq!(res.structured["ok"], true);
    let strategy = res.structured["link_strategy"].as_str().unwrap_or("");
    assert!(
        matches!(
            strategy,
            "typed_const_opt" | "typed_repair" | "typed_wasm" | "typed_root_lts"
        ),
        "unexpected link_strategy: {strategy}"
    );
    let mod_ir = res.structured["module"].clone();
    let run_res = eng
        .execute(
            "manifold_run",
            json!({
                "ir": mod_ir,
                "typed_args": [{"type": "f32", "value": 8.0}]
            }),
        )
        .expect("run synthesized f32 affine module on hidden x=8.0");
    assert_eq!(run_res.structured["ok"], true);
    let out = run_res.structured["result_scalar"]["value"]
        .as_f64()
        .expect("f64 value");
    assert!(
        (out - 4.05).abs() < 1e-4,
        "expected ~4.05 for 0.35*8 + 1.25, got {out}"
    );
}

#[test]
fn manifold_synth_zero_shot_prompt_and_hybrid_disambiguation() {
    let eng = vc_manifold::ManifoldEngine::new(vc_manifold::ManifoldConfig::default());

    // 1. 0-shot natural-language prompt -> executable Wasm module with zero I/O cases
    let zs = eng
        .execute(
            "manifold_synth",
            json!({
                "prompt": "Sign-extend two i32 arguments to i64 and return their 64-bit sum.",
                "param_types": ["i32", "i32"],
                "result_type": "i64"
            }),
        )
        .expect("0-shot prompt synth");
    assert_eq!(zs.structured["ok"], true);
    assert_eq!(zs.structured["link_strategy"], "nl_latent_bridge");
    assert!(zs.structured["wasm_bytes"].as_u64().unwrap_or(0) > 0);
    let zs_run = eng
        .execute(
            "manifold_run",
            json!({
                "ir": zs.structured["module"],
                "typed_args": [{"type": "i32", "value": 7}, {"type": "i32", "value": 5}]
            }),
        )
        .expect("run zero-shot decoded module");
    assert_eq!(zs_run.structured["ok"], true);

    // 2. Hybrid Ambiguous-I/O Disambiguation: {0->0, 2->4} fits BOTH x*x and x+x
    let ambig_cases = json!([
        {"args": [{"type": "i32", "value": 0}], "expect": {"type": "i32", "value": 0}},
        {"args": [{"type": "i32", "value": 2}], "expect": {"type": "i32", "value": 4}}
    ]);
    let sq = eng
        .execute(
            "manifold_synth",
            json!({
                "typed_cases": ambig_cases,
                "param_types": ["i32"],
                "result_type": "i32",
                "prompt": "Compute the square x * x of signed 32-bit integer x.",
                "smc_particles": 24,
                "pop_size": 32,
                "max_iters": 6,
                "seed": 42
            }),
        )
        .expect("hybrid square synth");
    assert_eq!(sq.structured["ok"], true);
    assert_eq!(sq.structured["link_strategy"], "nl_hybrid_fusion");
    let sq_hid = eng
        .execute(
            "manifold_run",
            json!({
                "ir": sq.structured["module"],
                "typed_args": [{"type": "i32", "value": 3}]
            }),
        )
        .expect("eval disambiguated square on x=3");
    assert_eq!(sq_hid.structured["result_scalar"]["value"], 9);

    let dbl = eng
        .execute(
            "manifold_synth",
            json!({
                "typed_cases": ambig_cases,
                "param_types": ["i32"],
                "result_type": "i32",
                "prompt": "Compute double x (x + x) for 32-bit integer x.",
                "smc_particles": 24,
                "pop_size": 32,
                "max_iters": 6,
                "seed": 42
            }),
        )
        .expect("hybrid double synth");
    assert_eq!(dbl.structured["ok"], true);
    assert_eq!(dbl.structured["link_strategy"], "nl_hybrid_fusion");
    let dbl_hid = eng
        .execute(
            "manifold_run",
            json!({
                "ir": dbl.structured["module"],
                "typed_args": [{"type": "i32", "value": 3}]
            }),
        )
        .expect("eval disambiguated double on x=3");
    assert_eq!(dbl_hid.structured["result_scalar"]["value"], 6);
}

#[test]
fn manifold_link_compose_typed_mixed_i64_f32_with_dsse_receipt() {
    let eng = vc_manifold::ManifoldEngine::new(vc_manifold::ManifoldConfig::default());
    let tmp = std::env::temp_dir().join(format!("vc-typed-dag-mcp-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("create temp dir");
    let key_path = tmp.join("ed25519.key");
    let wasm_path = tmp.join("dag.wasm");
    let receipt_path = tmp.join("dag.vcreceipt.json");
    let (sk_hex, pk_hex) = vc_verify::generate_ed25519_keypair().expect("generate ed25519 keypair");
    std::fs::write(&key_path, format!("{sk_hex}\n")).expect("write signing key");

    let s0_ref = json!({
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i64"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "i64_extend_i32_s"},
                {"op": "local_get", "index": 1},
                {"op": "i64_extend_i32_s"},
                {"op": "i64_sub"},
                {"op": "return"}
            ]
        }
    });
    let s1_ref = json!({
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["f32"], "results": ["f32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "f32_const", "value": 0.5},
                {"op": "f32_mul"},
                {"op": "f32_const", "value": 1.25},
                {"op": "f32_add"},
                {"op": "return"}
            ]
        }
    });
    let out = eng
        .execute(
            "manifold_link",
            json!({
                "action": "compose",
                "solver": "z3",
                "output_wasm": wasm_path.to_str().unwrap(),
                "receipt_out": receipt_path.to_str().unwrap(),
                "signing_key_file": key_path.to_str().unwrap(),
                "dag": {
                    "export_name": "run",
                    "stages": [
                        {
                            "name": "s0_widen_diff",
                            "params": ["i32", "i32"],
                            "result": "i64",
                            "ir": s0_ref,
                            "ref_ir": s0_ref,
                            "depends_on": [],
                            "effect": "pure"
                        },
                        {
                            "name": "s1_f32_affine",
                            "params": ["f32"],
                            "result": "f32",
                            "ir": s1_ref,
                            "ref_ir": s1_ref,
                            "depends_on": ["s0_widen_diff"],
                            "effect": "pure"
                        }
                    ],
                    "root_params": ["i32", "i32"],
                    "root_result": "f32",
                    "root_body": [
                        {"op": "local_get", "index": 0},
                        {"op": "local_get", "index": 1},
                        {"op": "call_local", "index": 0},
                        {"op": "i32_wrap_i64"},
                        {"op": "f32_convert_i32_s"},
                        {"op": "call_local", "index": 1},
                        {"op": "return"}
                    ],
                    "end_to_end_typed_cases": [
                        {
                            "args": [{"type": "i32", "value": 10}, {"type": "i32", "value": 4}],
                            "expect": {"type": "f32", "value": 4.25}
                        },
                        {
                            "args": [{"type": "i32", "value": -3}, {"type": "i32", "value": 5}],
                            "expect": {"type": "f32", "value": -2.75}
                        }
                    ]
                }
            }),
        )
        .expect("compose mixed typed DAG via manifold_link");
    assert_eq!(out.structured["ok"], true);
    assert_eq!(out.structured["e2e_passed"], 2);
    assert_eq!(out.structured["e2e_total"], 2);
    assert_eq!(out.structured["all_stages_z3_proven"], true);
    assert!(receipt_path.is_file());

    let ver = eng
        .execute(
            "manifold_verify",
            json!({
                "receipt_path": receipt_path.to_str().unwrap(),
                "wasm_path": wasm_path.to_str().unwrap(),
                "public_key": pk_hex
            }),
        )
        .expect("verify composed typed DAG DSSE receipt");
    assert_eq!(ver.structured["ok"], true);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn cli_and_mcp_wss_scale_and_root_lts_budget_parity() {
    let root = repo_root();
    let tc_json = serde_json::to_string(&json!([
        {"args": [{"type": "i32", "value": -13}, {"type": "i32", "value": 1}], "expect": {"type": "i64", "value": -12}},
        {"args": [{"type": "i32", "value": -1}, {"type": "i32", "value": 2}], "expect": {"type": "i64", "value": 1}},
        {"args": [{"type": "i32", "value": 0}, {"type": "i32", "value": 4}], "expect": {"type": "i64", "value": 4}},
        {"args": [{"type": "i32", "value": 4}, {"type": "i32", "value": 42}], "expect": {"type": "i64", "value": 46}}
    ]))
    .expect("serialize typed cases");

    let cli_out = Command::new(manifold_bin())
        .args([
            "synth",
            "--typed-cases-json",
            &tc_json,
            "--param-types",
            "i32,i32",
            "--result-type",
            "i64",
            "--wss-scale",
            "0.1",
            "--root-lts-budget",
            "64",
            "--smc-particles",
            "16",
            "--pop-size",
            "16",
            "--max-iters",
            "5",
            "--seed",
            "42",
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("run manifold synth with wss-scale and root-lts-budget");
    assert!(
        cli_out.status.success(),
        "cli failed: {}",
        String::from_utf8_lossy(&cli_out.stderr)
    );
    let cli_sc: Value = serde_json::from_slice(&cli_out.stdout).expect("parse cli json");
    assert_eq!(cli_sc["ok"], true);
    assert_eq!(cli_sc["solved_cases"], true);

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
    let _ = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": { "name": "wss-lts-parity", "version": "0.1" }
            }
        }),
    );
    writeln!(
        stdin,
        "{}",
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" })
    )
    .unwrap();
    stdin.flush().unwrap();

    let mcp_resp = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "manifold_synth",
                "arguments": {
                    "typed_cases": serde_json::from_str::<Value>(&tc_json).unwrap(),
                    "param_types": ["i32", "i32"],
                    "result_type": "i64",
                    "wss_scale": 0.1,
                    "root_lts_budget": 64,
                    "smc_particles": 16,
                    "pop_size": 16,
                    "max_iters": 5,
                    "seed": 42
                }
            }
        }),
    );
    drop(stdin);
    let _ = child.wait();
    assert_eq!(mcp_resp["result"]["isError"], false);
    let mcp_sc = &mcp_resp["result"]["structuredContent"];
    assert_eq!(mcp_sc["ok"], true);
    assert_eq!(mcp_sc["wasm_bytes"], cli_sc["wasm_bytes"]);
    assert_eq!(mcp_sc["ir_sha256"], cli_sc["ir_sha256"]);
    assert_eq!(mcp_sc["module"], cli_sc["module"]);
}

#[test]
fn manifold_synth_rejects_contradictory_io_and_reports_budget_meter() {
    let eng = vc_manifold::ManifoldEngine::new(vc_manifold::ManifoldConfig::default());

    let bad_scalar = eng.execute(
        "manifold_synth",
        json!({
            "io": "2->4; 2->9",
        }),
    );
    assert!(
        bad_scalar.is_err(),
        "contradictory scalar io must fail closed"
    );

    let bad_typed = eng.execute(
        "manifold_synth",
        json!({
            "typed_cases": [
                {"args": [{"type": "i64", "value": 5}], "expect": {"type": "i64", "value": 10}},
                {"args": [{"type": "i64", "value": 5}], "expect": {"type": "i64", "value": 11}}
            ]
        }),
    );
    assert!(
        bad_typed.is_err(),
        "contradictory typed_cases must fail closed"
    );

    let metered = eng
        .execute(
            "manifold_synth",
            json!({
                "typed_cases": [
                    {"args": [{"type": "i32", "value": 3}, {"type": "i32", "value": 4}], "expect": {"type": "i32", "value": 7}},
                    {"args": [{"type": "i32", "value": 10}, {"type": "i32", "value": -2}], "expect": {"type": "i32", "value": 8}}
                ],
                "budget_ms": 5000
            }),
        )
        .expect("metered typed synth");
    assert_eq!(metered.structured["ok"], true);
    let meter = &metered.structured["meter"];
    assert_eq!(meter["budget_ms"], 5000);
    assert_eq!(meter["budget_exhausted"], false);
    assert!(meter["elapsed_ms"].as_f64().is_some_and(|ms| ms >= 0.0));
    assert!(meter["phase_stop"].as_str().is_some());

    let zs = eng
        .execute(
            "manifold_synth",
            json!({
                "prompt": "Compute x + y for two i32 values.",
                "budget_ms": 10
            }),
        )
        .expect("zero-shot metered synth");
    assert_eq!(zs.structured["ok"], true);
    assert_eq!(zs.structured["meter"]["budget_ms"], 10);
}

#[test]
fn manifold_superopt_runs_probe_firewall_single_and_multi_export() {
    let eng = vc_manifold::ManifoldEngine::new(vc_manifold::ManifoldConfig::default());

    let single = eng
        .execute(
            "manifold_superopt",
            json!({
                "ir_tokens": "arg0 0 + ret",
                "num_params": 1,
                "verify_probes": true
            }),
        )
        .expect("single-export behavioral firewall");

    let effort_res = eng
        .execute(
            "manifold_synth",
            json!({
                "io": "1,2->3; -4,9->5",
                "effort": "balanced",
                "budget_ms": 5000
            }),
        )
        .expect("unified effort balanced preset");
    assert_eq!(effort_res.structured["ok"], true);
    assert_eq!(effort_res.structured["meter"]["budget_ms"], 5000);
    assert_eq!(single.structured["ok"], true);
    assert_eq!(single.structured["changed"], true);
    let fw = &single.structured["firewall"];
    assert_eq!(fw["passed"], true);
    assert_eq!(fw["probes_run"], 16);
    assert_eq!(fw["probes_agreed"], 16);
    assert!(
        fw["opt_fuel_total"].as_u64().unwrap_or(u64::MAX)
            <= fw["orig_fuel_total"].as_u64().unwrap_or(0)
    );

    let tmp = std::env::temp_dir().join(format!("vc-probe-fw-cert-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("create tmp dir");
    let wasm_path = tmp.join("mod.wasm");
    let emit = eng
        .execute(
            "manifold_superopt",
            json!({
                "ir_tokens": "arg0 0 + ret",
                "num_params": 1,
                "output_wasm": wasm_path.to_str().unwrap()
            }),
        )
        .expect("emit wasm");
    assert_eq!(emit.structured["ok"], true);

    let cert = eng
        .execute(
            "manifold_superopt",
            json!({
                "wasm_path": wasm_path.to_str().unwrap(),
                "all_exports": true,
                "verify_probes": true
            }),
        )
        .expect("multi-export certify with probe firewall");
    assert_eq!(cert.structured["ok"], true);
    let exp0 = &cert.structured["certify_summary"]["exports"][0];
    assert_eq!(exp0["status"], "certified");
    assert_eq!(exp0["firewall"]["passed"], true);
    assert_eq!(exp0["firewall"]["probes_agreed"], 16);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[allow(clippy::expect_used)]
fn write_synthetic_direct_decoder(path: &std::path::Path, d_in: usize) {
    use vc_bridge::{typed_token_id_by_name, DIRECT_DECODER_ARCH, TYPED_VOCAB_SIZE};
    let d = 32usize;
    let n_heads = 4usize;
    let d_ff = 64usize;
    let vocab = TYPED_VOCAB_SIZE;
    let max_seq = 12usize;
    let max_enc = 8usize;
    let max_sigs = 8usize;

    let mut lm_bias = vec![-20.0f32; vocab];
    lm_bias[typed_token_id_by_name("local_get_0").expect("local_get_0")] = 10.0;
    lm_bias[typed_token_id_by_name("return").expect("return")] = 5.0;
    let mut sig_bias = vec![-5.0f32; max_sigs];
    sig_bias[0] = 5.0;

    let tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
        ("ln_in.weight", vec![d_in], vec![1.0; d_in]),
        ("ln_in.bias", vec![d_in], vec![0.0; d_in]),
        ("in_proj.weight", vec![d, d_in], vec![0.01; d * d_in]),
        ("in_proj.bias", vec![d], vec![0.0; d]),
        ("enc_pos_emb", vec![max_enc, d], vec![0.0; max_enc * d]),
        ("kv_ln.weight", vec![d], vec![1.0; d]),
        ("kv_ln.bias", vec![d], vec![0.0; d]),
        (
            "sig_head.weight",
            vec![max_sigs, d],
            vec![0.0; max_sigs * d],
        ),
        ("sig_head.bias", vec![max_sigs], sig_bias),
        ("tok_emb.weight", vec![vocab, d], vec![0.01; vocab * d]),
        (
            "dec_pos_emb.weight",
            vec![max_seq + 1, d],
            vec![0.0; (max_seq + 1) * d],
        ),
        ("sig_emb.weight", vec![max_sigs, d], vec![0.0; max_sigs * d]),
        ("blocks.0.ln1.weight", vec![d], vec![1.0; d]),
        ("blocks.0.ln1.bias", vec![d], vec![0.0; d]),
        (
            "blocks.0.self_qkv.weight",
            vec![3 * d, d],
            vec![0.01; 3 * d * d],
        ),
        ("blocks.0.self_qkv.bias", vec![3 * d], vec![0.0; 3 * d]),
        ("blocks.0.self_out.weight", vec![d, d], vec![0.01; d * d]),
        ("blocks.0.self_out.bias", vec![d], vec![0.0; d]),
        ("blocks.0.ln_cross.weight", vec![d], vec![1.0; d]),
        ("blocks.0.ln_cross.bias", vec![d], vec![0.0; d]),
        ("blocks.0.cross_q.weight", vec![d, d], vec![0.01; d * d]),
        ("blocks.0.cross_q.bias", vec![d], vec![0.0; d]),
        (
            "blocks.0.cross_kv.weight",
            vec![2 * d, d],
            vec![0.01; 2 * d * d],
        ),
        ("blocks.0.cross_kv.bias", vec![2 * d], vec![0.0; 2 * d]),
        ("blocks.0.cross_out.weight", vec![d, d], vec![0.01; d * d]),
        ("blocks.0.cross_out.bias", vec![d], vec![0.0; d]),
        ("blocks.0.ln2.weight", vec![d], vec![1.0; d]),
        ("blocks.0.ln2.bias", vec![d], vec![0.0; d]),
        ("blocks.0.fc1.weight", vec![d_ff, d], vec![0.01; d_ff * d]),
        ("blocks.0.fc1.bias", vec![d_ff], vec![0.0; d_ff]),
        ("blocks.0.fc2.weight", vec![d, d_ff], vec![0.01; d * d_ff]),
        ("blocks.0.fc2.bias", vec![d], vec![0.0; d]),
        ("ln_f.weight", vec![d], vec![1.0; d]),
        ("ln_f.bias", vec![d], vec![0.0; d]),
        ("lm_head.weight", vec![vocab, d], vec![0.0; vocab * d]),
        ("lm_head.bias", vec![vocab], lm_bias),
    ];

    let mut hdr = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    for (k, v) in [
        ("arch", DIRECT_DECODER_ARCH.to_string()),
        ("d_in", d_in.to_string()),
        ("d_model", d.to_string()),
        ("n_layers", "1".into()),
        ("n_heads", n_heads.to_string()),
        ("d_ff", d_ff.to_string()),
        ("vocab_size", vocab.to_string()),
        ("max_seq_len", max_seq.to_string()),
        ("max_enc_len", max_enc.to_string()),
        ("max_sigs", max_sigs.to_string()),
    ] {
        meta.insert(k.into(), Value::String(v));
    }
    hdr.insert("__metadata__".into(), Value::Object(meta));
    let mut data = Vec::new();
    for (name, shape, vals) in tensors {
        let start = data.len();
        for f in vals {
            data.extend_from_slice(&f.to_le_bytes());
        }
        let end = data.len();
        hdr.insert(
            name.into(),
            json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let mut hdr_bytes = serde_json::to_vec(&Value::Object(hdr)).expect("serialize header");
    while !hdr_bytes.len().is_multiple_of(8) {
        hdr_bytes.push(b' ');
    }
    let mut out = (hdr_bytes.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&data);
    std::fs::write(path, out).expect("write synthetic direct decoder");
}

#[test]
fn manifold_synth_hidden_states_feedback_and_typed_link_builtin() {
    let eng = vc_manifold::ManifoldEngine::new(vc_manifold::ManifoldConfig::default());
    let dec_path = std::env::temp_dir().join(format!(
        "vc_sync_test_direct_dec_{}.safetensors",
        std::process::id()
    ));
    write_synthetic_direct_decoder(&dec_path, 64);
    let dec_str = dec_path.to_string_lossy().to_string();
    let hs0: Value = json!([vec![0.5f32; 64], vec![-0.25f32; 64], vec![0.1f32; 64],]);

    // 1. Multi-token `hidden_states` zero-shot synthesis via DirectLatentWasmDecoder
    let zs = eng
        .execute(
            "manifold_synth",
            json!({
                "hidden_states": hs0.clone(),
                "adapter_weights": dec_str,
                "param_types": ["i32"],
                "result_type": "i32",
                "effort": "fast"
            }),
        )
        .expect("hidden_states zero-shot synth");
    assert_eq!(zs.structured["ok"], true);
    assert_eq!(zs.structured["link_strategy"], "direct_latent_zero_shot");
    assert!(zs.structured["wasm_bytes"].as_u64().unwrap_or(0) > 0);
    let zs_run = eng
        .execute(
            "manifold_run",
            json!({
                "ir": zs.structured["module"],
                "typed_args": [{"type": "i32", "value": 10}]
            }),
        )
        .expect("run zero-shot direct decoder module");
    assert_eq!(zs_run.structured["ok"], true);

    // 2. Closed-loop latent feedback (`hidden_states` + `typed_cases` on a shifted target)
    let fb = eng
        .execute(
            "manifold_synth",
            json!({
                "hidden_states": hs0,
                "adapter_weights": dec_str,
                "typed_cases": [
                    {"args": [{"type": "i32", "value": 0}], "expect": {"type": "i32", "value": 3}},
                    {"args": [{"type": "i32", "value": 5}], "expect": {"type": "i32", "value": 8}},
                    {"args": [{"type": "i32", "value": -4}], "expect": {"type": "i32", "value": -1}}
                ],
                "param_types": ["i32"],
                "result_type": "i32",
                "effort": "balanced"
            }),
        )
        .expect("closed-loop latent feedback synth");
    assert_eq!(fb.structured["ok"], true);
    assert_eq!(fb.structured["solved_cases"], true);
    let fb_run = eng
        .execute(
            "manifold_run",
            json!({
                "ir": fb.structured["module"],
                "typed_args": [{"type": "i32", "value": 100}]
            }),
        )
        .expect("run closed-loop feedback module");
    assert_eq!(fb_run.structured["result_scalar"]["value"], 103);
    // A changed explicit checkpoint must not reuse the previous decoder.
    std::fs::write(&dec_path, b"invalid checkpoint").unwrap();
    assert!(eng
        .execute(
            "manifold_synth",
            json!({
                "hidden_states": hs0,
                "adapter_weights": dec_str,
                "param_types": ["i32"],
                "result_type": "i32",
                "effort": "fast"
            })
        )
        .is_err());
    let _ = std::fs::remove_file(&dec_path);

    // 3. Typed `link_builtin: true` (`std.math::gcd`)
    let linked = eng
        .execute(
            "manifold_synth",
            json!({
                "typed_cases": [
                    {"args": [{"type": "i32", "value": 48}, {"type": "i32", "value": 18}], "expect": {"type": "i32", "value": 6}},
                    {"args": [{"type": "i32", "value": 35}, {"type": "i32", "value": 14}], "expect": {"type": "i32", "value": 7}},
                    {"args": [{"type": "i32", "value": 27}, {"type": "i32", "value": 0}], "expect": {"type": "i32", "value": 27}}
                ],
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "link_builtin": true,
                "effort": "balanced"
            }),
        )
        .expect("typed link_builtin gcd");
    assert_eq!(linked.structured["ok"], true);
    assert_eq!(linked.structured["solved_cases"], true);
    assert!(linked.structured["wasm_bytes"].as_u64().unwrap_or(0) > 0);
}

#[allow(clippy::cast_possible_truncation)]
fn f32_to_f16_le(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let frac = bits & 0x007F_FFFF;
    let h = if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7BFF
    } else {
        let mut h_exp = (exp as u16) << 10;
        let mut h_mant = (frac >> 13) as u16;
        if (frac & 0x1000) != 0 && ((frac & 0x0FFF) != 0 || (h_mant & 1) != 0) {
            h_mant = h_mant.saturating_add(1);
            if h_mant >= 1024 {
                h_mant = 0;
                h_exp = h_exp.saturating_add(1 << 10);
            }
        }
        sign | h_exp | h_mant
    };
    h.to_le_bytes()
}

#[test]
fn f16_b64_and_binary_latent_server_match_json_and_return_feedback_tensors() {
    use std::io::Cursor;

    let eng = ManifoldEngine::new(ManifoldConfig::default());
    let dec_path = std::env::temp_dir().join(format!(
        "vc_bin_test_direct_dec_{}.safetensors",
        std::process::id()
    ));
    write_synthetic_direct_decoder(&dec_path, 64);
    let dec_str = dec_path.to_string_lossy().to_string();
    let hs0_rows = vec![vec![0.5f32; 64], vec![-0.25f32; 64], vec![0.1f32; 64]];
    let hs0_json = json!(hs0_rows);
    let t_dim = hs0_rows.len();
    let d_dim = hs0_rows[0].len();

    let mut raw_f16 = Vec::with_capacity(t_dim * d_dim * 2);
    let mut raw_f32 = Vec::with_capacity(t_dim * d_dim * 4);
    for row in &hs0_rows {
        for &f in row {
            raw_f16.extend_from_slice(&f32_to_f16_le(f));
            raw_f32.extend_from_slice(&f.to_le_bytes());
        }
    }
    let b64 = BASE64_STD.encode(&raw_f16);

    // 1. JSON `hidden_states` vs compact `hidden_states_f16_b64`
    let json_res = eng
        .execute(
            "manifold_synth",
            json!({
                "hidden_states": hs0_json.clone(),
                "adapter_weights": dec_str,
                "param_types": ["i32"],
                "result_type": "i32",
                "effort": "fast"
            }),
        )
        .expect("json zero-shot");
    let b64_res = eng
        .execute(
            "manifold_synth",
            json!({
                "hidden_states_f16_b64": b64,
                "hidden_states_shape": [t_dim, d_dim],
                "adapter_weights": dec_str,
                "param_types": ["i32"],
                "result_type": "i32",
                "effort": "fast"
            }),
        )
        .expect("f16_b64 zero-shot");
    assert_eq!(b64_res.structured["ok"], true);
    assert_eq!(
        b64_res.structured["ir_sha256"],
        json_res.structured["ir_sha256"]
    );

    // Fail-closed validation checks
    assert!(eng
        .execute(
            "manifold_synth",
            json!({
                "hidden_states_f16_b64": b64,
                "hidden_states_shape": [t_dim + 1, d_dim],
            }),
        )
        .is_err());
    assert!(eng
        .execute(
            "manifold_synth",
            json!({
                "hidden_states_shape": [t_dim, d_dim],
                "io": "1,2->3"
            }),
        )
        .is_err());
    assert!(eng
        .execute(
            "manifold_synth",
            json!({
                "hidden_states": hs0_json,
                "hidden_states_f16_b64": b64,
                "hidden_states_shape": [t_dim, d_dim],
            }),
        )
        .is_err());

    // 2. Binary `serve_latent_stream` protocol: ping + f32 zero-shot + f16 closed-loop feedback
    let mut req_stream = Vec::new();
    let push_frame = |buf: &mut Vec<u8>, meta: &Value, payload: &[u8]| {
        let mb = serde_json::to_vec(meta).expect("serialize meta");
        buf.extend_from_slice(&(mb.len() as u32).to_le_bytes());
        buf.extend_from_slice(&mb);
        buf.extend_from_slice(payload);
    };
    push_frame(
        &mut req_stream,
        &json!({"op": "ping", "args": [], "shape":[1,1], "dtype":"f32"}),
        &[0; 4],
    );
    push_frame(&mut req_stream, &json!({"op": "ping"}), &[]);
    push_frame(
        &mut req_stream,
        &json!({
            "op": "synth",
            "shape": [t_dim, d_dim],
            "dtype": "f32",
            "args": {"adapter_weights": dec_str, "param_types": ["i32"], "result_type": "i32", "effort": "fast"}
        }),
        &raw_f32,
    );
    push_frame(
        &mut req_stream,
        &json!({
            "op": "synth",
            "shape": [t_dim, d_dim],
            "dtype": "f16",
            "args": {
                "adapter_weights": dec_str,
                "typed_cases": [
                    {"args": [{"type": "i32", "value": 0}], "expect": {"type": "i32", "value": 3}},
                    {"args": [{"type": "i32", "value": 5}], "expect": {"type": "i32", "value": 8}},
                    {"args": [{"type": "i32", "value": -4}], "expect": {"type": "i32", "value": -1}}
                ],
                "param_types": ["i32"],
                "result_type": "i32",
                "effort": "balanced"
            }
        }),
        &raw_f16,
    );
    req_stream.extend_from_slice(&0u32.to_le_bytes());

    let mut resp_stream = Vec::new();
    serve_latent_stream(&eng, Cursor::new(&req_stream), &mut resp_stream)
        .expect("serve binary latent stream");

    let mut off = 0usize;
    let mut read_resp = || -> (Value, Vec<u8>) {
        let mlen = u32::from_le_bytes(resp_stream[off..off + 4].try_into().expect("mlen")) as usize;
        let tlen =
            u32::from_le_bytes(resp_stream[off + 4..off + 8].try_into().expect("tlen")) as usize;
        off += 8;
        let meta: Value =
            serde_json::from_slice(&resp_stream[off..off + mlen]).expect("parse resp meta");
        off += mlen;
        let tensors = resp_stream[off..off + tlen].to_vec();
        off += tlen;
        (meta, tensors)
    };

    assert_eq!(read_resp().0["ok"], false);
    let (ping_meta, ping_tensors) = read_resp();
    assert_eq!(ping_meta["ok"], true);
    assert_eq!(ping_meta["protocol"], LATENT_BIN_PROTOCOL);
    assert_eq!(ping_tensors, [] as [u8; 0]);

    let (zs_meta, zs_tensors) = read_resp();
    assert_eq!(zs_meta["ok"], true);
    assert_eq!(
        zs_meta["result"]["ir_sha256"],
        json_res.structured["ir_sha256"]
    );
    assert_eq!(zs_tensors.len(), 0);

    let (fb_meta, fb_tensors) = read_resp();
    assert_eq!(fb_meta["ok"], true);
    assert_eq!(fb_meta["result"]["solved_cases"], true);
    assert_eq!(fb_meta["feedback_layout"]["z_spec"], json!([0, 1024]));
    assert_eq!(fb_meta["feedback_layout"]["z_obs"], json!([1024, 1024]));
    assert_eq!(fb_tensors.len(), 2048);
    assert_eq!(off, resp_stream.len());
    let _ = std::fs::remove_file(&dec_path);
}

#[test]
fn exec4b_catalog_is_opt_in_and_never_exposes_model_management() -> anyhow::Result<()> {
    let cli = Command::new(manifold_bin())
        .args(["tools", "--exec-4b", "--json"])
        .output()?;
    let catalog: Vec<Value> = serde_json::from_slice(&cli.stdout)?;
    assert_eq!(catalog.len(), 8);
    assert_eq!(catalog[7]["name"], "manifold_execute");
    let mut child = Command::new(manifold_bin())
        .args(["mcp", "--exec-4b"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| anyhow::anyhow!("no stdin"))?;
    let mut stdout = BufReader::new(
        child
            .stdout
            .take()
            .ok_or_else(|| anyhow::anyhow!("no stdout"))?,
    );
    let list = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
    );
    let tools = &list["result"]["tools"];
    assert_eq!(tools.as_array().map(Vec::len), Some(8));
    assert_eq!(tools[7]["inputSchema"], catalog[7]["input_schema"]);
    assert_eq!(tools[7]["outputSchema"], catalog[7]["output_schema"]);
    for args in [
        json!({"prompt":"popcount(x)","input":[1,2]}),
        json!({"prompt":"x XOR y","input":[1]}),
        json!({"prompt":"x","input":[1],"cases":[{"args":[1],"expect_i32":1}]}),
        json!({"prompt":"x","input":[1],"cases":[{"args":[2],"expect_i32":2},{"args":[2],"expect_i32":2}]}),
        json!({"prompt":"x","input":[true]}),
        json!({"prompt":"x","input":[1],"action":"remove"}),
    ] {
        let result = send_rpc(
            &mut stdin,
            &mut stdout,
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"manifold_execute","arguments":args}}),
        );
        assert_eq!(result["result"]["isError"], true);
    }
    drop(stdin);
    assert!(child.wait()?.success());
    Ok(())
}

#[test]
fn compact_bits_catalog_and_execution() -> anyhow::Result<()> {
    let cli = Command::new(manifold_bin())
        .args(["bits", "9 4 xor popcnt", "--json"])
        .output()?;
    assert!(cli.status.success());
    let answer: Value = serde_json::from_slice(&cli.stdout)?;
    assert_eq!(answer["result"], 3);
    let mut child = Command::new(manifold_bin())
        .args(["mcp", "--bits-only"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| anyhow::anyhow!("missing stdin"))?;
    let mut stdout = BufReader::new(
        child
            .stdout
            .take()
            .ok_or_else(|| anyhow::anyhow!("missing stdout"))?,
    );
    let list = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
    );
    let tools = &list["result"]["tools"];
    assert_eq!(tools.as_array().map(Vec::len), Some(1));
    assert_eq!(tools[0]["name"], "manifold_bits");
    for name in ["manifold_bits", "manifold_run"] {
        let r = send_rpc(
            &mut stdin,
            &mut stdout,
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":name,"arguments":{"program":"9 4 xor popcnt"}}}),
        );
        if name == "manifold_bits" {
            assert_eq!(r["result"]["structuredContent"], answer);
        } else {
            assert_eq!(r["error"]["code"], -32602);
        }
    }
    drop(stdin);
    assert!(child.wait()?.success());
    Ok(())
}

#[test]
fn agent_profile_solves_batches_and_reports_errors() -> anyhow::Result<()> {
    let cli = |args: &[&str]| {
        Command::new(manifold_bin())
            .arg("--json")
            .args(args)
            .output()
    };
    let out = cli(&[
        "solve",
        "Count the differing bits between x and y",
        "--input",
        "[215,107]",
    ])?;
    let answer: Value = serde_json::from_slice(&out.stdout)?;
    assert_eq!(answer["result"], 5);
    assert_eq!(answer["model_used"], false);
    let batch = cli(&[
        "solve",
        "x - y",
        "--input",
        "[[7,9],[2,-8],[-2147483648,1]]",
    ])?;
    let expected: Value = serde_json::from_slice(&batch.stdout)?;
    assert_eq!(expected["result"], json!([-2, 10, i32::MAX]));
    let tools = cli(&["tools", "--compact", "--exec-4b", "--brief"])?;
    assert_eq!(
        serde_json::from_slice::<Value>(&tools.stdout)?,
        json!(["manifold_solve", "manifold_execute"])
    );
    for (args, code) in [
        (vec!["solve"], "invalid_arguments"),
        (vec!["solve", "x", "--input", "["], "invalid_json"),
        (
            vec!["solve", "x", "--input", "[[1],[2,3]]"],
            "operation_failed",
        ),
        (vec!["solve", "x", "--input", "[1,2]"], "operation_failed"),
        (vec!["solve", "x", "--input", "[true]"], "operation_failed"),
        (
            vec!["solve", "x", "--input", "[2147483648]"],
            "operation_failed",
        ),
        (
            vec!["solve", "popcount(x) plus one", "--input", "[1]"],
            "operation_failed",
        ),
    ] {
        let output = cli(&args)?;
        assert!(!output.status.success());
        assert_eq!(output.stdout, [] as [u8; 0]);
        assert_eq!(
            serde_json::from_slice::<Value>(&output.stderr)?["error"]["code"],
            code
        );
    }
    let mut child = Command::new(manifold_bin())
        .args(["mcp", "--compact"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| anyhow::anyhow!("missing stdin"))?;
    let mut stdout = BufReader::new(
        child
            .stdout
            .take()
            .ok_or_else(|| anyhow::anyhow!("missing stdout"))?,
    );
    let mut call = |args: Value| {
        send_rpc(
            &mut stdin,
            &mut stdout,
            json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"manifold_solve","arguments":args}}),
        )
    };
    let result = call(json!({"prompt":"x - y","input":[[7,9],[2,-8],[i32::MIN,1]]}));
    assert_eq!(result["result"]["structuredContent"], expected);
    let bad = call(json!({"prompt":"x","input":[1],"surprise":true}));
    assert_eq!(
        bad["result"]["_meta"]["vectorcompiler/error"]["retryable"],
        false
    );
    drop(stdin);
    assert!(child.wait()?.success());
    Ok(())
}

#[test]
fn attached_solve_is_request_scoped() -> anyhow::Result<()> {
    let mut child = Command::new(manifold_bin())
        .args(["mcp", "--compact", "--attached"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let tools = send_rpc(
        &mut stdin,
        &mut stdout,
        json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
    );
    let props = &tools["result"]["tools"][0]["inputSchema"]["properties"];
    assert!(props.get("prompt").is_some() && props.get("input").is_none());
    let mut call = |args: Value, rows: Option<Value>| {
        let mut params = json!({"name":"manifold_solve","arguments":args});
        if let Some(table) = rows {
            params["_meta"] = json!({"vectorcompiler/input":table});
        }
        send_rpc(
            &mut stdin,
            &mut stdout,
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":params}),
        )
    };
    let args = json!({"prompt":"(x-y)*z"});
    let valid = call(args.clone(), Some(json!([[7, 3, 2], [4, 8, 3]])));
    assert_eq!(
        valid["result"]["structuredContent"]["result"],
        json!([8, -12])
    );
    assert_eq!(call(json!({"prompt":"1"}), None)["error"]["code"], -32602);
    for bad in [
        json!([]),
        json!([1]),
        json!([[]]),
        json!([[1, 2, 3], [4]]),
        json!([[1, 2, true]]),
        json!([[1, 2, 2_147_483_648_i64]]),
        json!(vec![vec![1, 2, 3]; 65]),
    ] {
        let result = call(args.clone(), Some(bad));
        assert!(result.get("error").is_some() || result["result"]["isError"] == true);
    }
    let conflict = call(json!({"prompt":"x","input":[3]}), Some(json!([[1]])));
    assert_eq!(conflict["result"]["isError"], true);
    let next = call(json!({"prompt":"popcount(~x & y)"}), Some(json!([[1, 7]])));
    assert_eq!(next["result"]["structuredContent"]["result"], json!([2]));
    drop(stdin);
    assert!(child.wait()?.success());
    Ok(())
}

#[test]
fn solve_from_pipe() -> anyhow::Result<()> {
    for (input, ok) in [
        ("[[2,3,4],[1,1,0]]".to_owned(), true),
        ("[]".to_owned() + " ".repeat(16383).as_str(), false),
        ("[[1]] trailing".to_owned(), false),
    ] {
        let mut child = Command::new(manifold_bin())
            .args(["solve", "x+y*z", "--input", "-", "--json"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        child.stdin.take().unwrap().write_all(input.as_bytes())?;
        let out = child.wait_with_output()?;
        assert_eq!(out.status.success(), ok);
        if ok {
            assert_eq!(
                serde_json::from_slice::<Value>(&out.stdout)?["result"],
                json!([14, 1])
            );
        }
    }
    Ok(())
}

#[test]
fn array_execution_is_opt_in_and_separate_from_scalar_execution() -> anyhow::Result<()> {
    for (flags, expected) in [
        (vec![], json!(["manifold_solve"])),
        (
            vec!["--exec-14b"],
            json!(["manifold_solve", "manifold_execute_array"]),
        ),
        (
            vec!["--exec-14b", "--exec-4b"],
            json!([
                "manifold_solve",
                "manifold_execute",
                "manifold_execute_array"
            ]),
        ),
    ] {
        let out = Command::new(manifold_bin())
            .args(["tools", "--compact", "--brief", "--json"])
            .args(flags)
            .output()?;
        assert_eq!(serde_json::from_slice::<Value>(&out.stdout)?, expected);
    }
    let mut child = Command::new(manifold_bin())
        .args(["mcp", "--compact", "--exec-14b"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut input = child.stdin.take().ok_or_else(|| anyhow::anyhow!("stdin"))?;
    let mut output = BufReader::new(
        child
            .stdout
            .take()
            .ok_or_else(|| anyhow::anyhow!("stdout"))?,
    );
    let list = send_rpc(
        &mut input,
        &mut output,
        json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
    );
    let tool = &list["result"]["tools"][1];
    assert_eq!(tool["name"], "manifold_execute_array");
    assert_eq!(tool["inputSchema"]["properties"]["input"]["maxItems"], 256);
    for name in ["manifold_execute", "manifold_execute_array"] {
        let resp = send_rpc(
            &mut input,
            &mut output,
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":name,"arguments":{"prompt":"sum","input":[],"pull":true}}}),
        );
        assert!(resp["result"]["isError"] == true || resp.get("error").is_some());
    }
    drop(input);
    child.wait()?;
    Ok(())
}
