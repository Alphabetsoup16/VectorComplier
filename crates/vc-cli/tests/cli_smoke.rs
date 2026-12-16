//! Smoke tests for the `vectorc` binary (compile / digest / inspect / run / synthesize / eval).
//!
//! Shell failure dumps (`scripts/dump-eval-failures.sh`, `scripts/batch-eval-training-shard.sh`)
//! are documented in `docs/DEBUGGING_DECODE.md` and not run from `cargo test`.

use std::path::PathBuf;
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn vectorc() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_vectorc"))
}

fn take_sha256_hex_line(output: &[u8]) -> String {
    let text = String::from_utf8_lossy(output);
    for line in text.lines() {
        let t = line.trim();
        if t.len() == 64 && t.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return t.to_string();
        }
    }
    panic!("expected lowercase SHA-256 hex line in output:\n{text}");
}

#[test]
fn compile_add_fixture() {
    let root = repo_root();
    let input = root.join("benchmarks/programs/add.vcir");
    let out = std::env::temp_dir().join(format!("vectorc-add-{}.wasm", std::process::id()));

    let status = Command::new(vectorc())
        .args([
            "compile",
            "-i",
            input.to_str().expect("utf-8 path"),
            "-o",
            out.to_str().expect("utf-8 path"),
        ])
        .current_dir(&root)
        .status()
        .expect("spawn vectorc");

    assert!(status.success(), "compile failed");
    let meta = std::fs::metadata(&out).expect("wasm output");
    assert!(meta.len() > 0, "empty wasm");
    let _ = std::fs::remove_file(&out);
}

#[test]
fn digest_vcir_fixture_is_hex64() {
    let root = repo_root();
    let input = root.join("benchmarks/programs/add.vcir");
    let output = Command::new(vectorc())
        .args(["digest", "-i", input.to_str().expect("utf-8 path")])
        .current_dir(&root)
        .output()
        .expect("spawn digest");

    assert!(output.status.success(), "digest failed");
    let line = take_sha256_hex_line(&output.stdout);
    assert_eq!(line.len(), 64);
    assert!(
        line.chars().all(|c| c.is_ascii_hexdigit()),
        "not hex: {line}"
    );
    assert_eq!(line, line.to_ascii_lowercase());
}

#[test]
fn inspect_vcir_fixture_json() {
    let root = repo_root();
    let input = root.join("benchmarks/programs/add.vcir");
    let output = Command::new(vectorc())
        .args([
            "inspect",
            "-i",
            input.to_str().expect("utf-8 path"),
            "--json",
        ])
        .env("RUST_LOG", "warn")
        .current_dir(&root)
        .output()
        .expect("spawn inspect --json");

    assert!(
        output.status.success(),
        "inspect --json failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let summary: serde_json::Value =
        serde_json::from_str(stdout.trim()).expect("parse inspect JSON stdout");
    let obj = summary.as_object().expect("inspect JSON root object");
    for key in [
        "export_name",
        "program_ir_version",
        "params",
        "results",
        "instruction_tree_nodes",
        "max_control_nesting_depth",
        "opcode_histogram",
    ] {
        assert!(obj.contains_key(key), "missing key {key}: {stdout}");
    }
    assert_eq!(summary["export_name"], "run");
    assert!(summary["opcode_histogram"].is_object());
}

#[test]
fn inspect_vcir_fixture_summary() {
    let root = repo_root();
    let input = root.join("benchmarks/programs/add.vcir");
    let output = Command::new(vectorc())
        .args(["inspect", "-i", input.to_str().expect("utf-8 path")])
        .current_dir(&root)
        .output()
        .expect("spawn inspect");

    assert!(output.status.success(), "inspect failed");
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        combined.contains("instruction_tree_nodes"),
        "missing metrics: {combined}"
    );
    assert!(
        combined.contains("validate_module: OK"),
        "missing OK marker: {combined}"
    );
}

#[test]
fn compile_print_digest_matches_file_digest() {
    let root = repo_root();
    let input = root.join("benchmarks/programs/add.vcir");
    let wasm = std::env::temp_dir().join(format!("vectorc-digest-{}.wasm", std::process::id()));

    let compiled = Command::new(vectorc())
        .args([
            "compile",
            "-i",
            input.to_str().expect("utf-8 path"),
            "-o",
            wasm.to_str().expect("utf-8 path"),
            "--print-digest",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn compile --print-digest");

    assert!(
        compiled.status.success(),
        "compile failed: {}",
        String::from_utf8_lossy(&compiled.stderr)
    );

    let printed = take_sha256_hex_line(&compiled.stdout);

    let direct = Command::new(vectorc())
        .args(["digest", "-i", wasm.to_str().expect("utf-8 path")])
        .current_dir(&root)
        .output()
        .expect("spawn digest wasm");

    assert!(direct.status.success(), "digest wasm failed");
    let from_cmd = take_sha256_hex_line(&direct.stdout);

    assert_eq!(printed, from_cmd);
    let _ = std::fs::remove_file(&wasm);
}

#[test]
fn bench_add_manifest_matches_check_oracle() {
    let root = repo_root();
    let manifest = root.join("benchmarks/manifests/add.json");
    let input = root.join("benchmarks/programs/add.vcir");

    let bench = Command::new(vectorc())
        .args(["bench", "-m", manifest.to_str().expect("utf-8 path")])
        .current_dir(&root)
        .output()
        .expect("spawn bench");
    assert!(bench.status.success(), "bench failed");

    let check = Command::new(vectorc())
        .args([
            "check",
            "-i",
            input.to_str().expect("utf-8 path"),
            "-m",
            manifest.to_str().expect("utf-8 path"),
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn check");
    assert!(check.status.success(), "check failed");
    let summary: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&check.stdout).trim())
            .expect("parse check JSON");
    assert_eq!(summary["ok"], true);
    assert_eq!(summary["cases_passed"], summary["cases_total"]);
}

#[test]
fn check_add_vcir_against_manifest() {
    let root = repo_root();
    let input = root.join("benchmarks/programs/add.vcir");
    let manifest = root.join("benchmarks/manifests/add.json");
    let output = Command::new(vectorc())
        .args([
            "check",
            "-i",
            input.to_str().expect("utf-8 path"),
            "-m",
            manifest.to_str().expect("utf-8 path"),
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn check");

    assert!(
        output.status.success(),
        "check failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&output.stdout).trim())
            .expect("parse check JSON");
    assert_eq!(summary["ok"], true);
    assert_eq!(summary["validate_ok"], true);
    assert_eq!(summary["compile_ok"], true);
    assert_eq!(summary["run_ok"], true);
}

#[test]
fn eval_add_vcir_against_vectorbench_v0() {
    let root = repo_root();
    let input = root.join("benchmarks/programs/add.vcir");
    let suite = root.join("benchmarks/vectorbench_v0/suite.json");
    let output = Command::new(vectorc())
        .args([
            "eval",
            "-i",
            input.to_str().expect("utf-8 path"),
            "--suite",
            suite.to_str().expect("utf-8 path"),
            "--task",
            "add_i32",
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn eval");

    assert!(
        output.status.success(),
        "eval failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&output.stdout).trim())
            .expect("parse eval JSON");
    assert_eq!(summary["suite_id"], "vectorbench_v0");
    assert_eq!(summary["ok"], true);
    assert_eq!(summary["metrics"]["tasks_passed"], 1);
    assert_eq!(summary["metrics"]["execute_rate"], 1.0);
}

#[test]
fn run_compiled_add() {
    let root = repo_root();
    let input = root.join("benchmarks/programs/add.vcir");
    let out = std::env::temp_dir().join(format!("vectorc-run-{}.wasm", std::process::id()));

    let compile = Command::new(vectorc())
        .args([
            "compile",
            "-i",
            input.to_str().expect("utf-8 path"),
            "-o",
            out.to_str().expect("utf-8 path"),
        ])
        .current_dir(&root)
        .status()
        .expect("spawn compile");
    assert!(compile.success());

    let run = Command::new(vectorc())
        .args([
            "run",
            "-i",
            out.to_str().expect("utf-8 path"),
            "-e",
            "run",
            "-f",
            "100000",
            "-a",
            "40,2",
            "--expect",
            "42",
        ])
        .current_dir(&root)
        .status()
        .expect("spawn run");
    assert!(run.success(), "run failed");
    let _ = std::fs::remove_file(&out);
}

#[test]
fn run_compiled_add_with_wall_ms() {
    let root = repo_root();
    let input = root.join("benchmarks/programs/add.vcir");
    let out = std::env::temp_dir().join(format!("vectorc-wall-{}.wasm", std::process::id()));

    let compile = Command::new(vectorc())
        .args([
            "compile",
            "-i",
            input.to_str().expect("utf-8 path"),
            "-o",
            out.to_str().expect("utf-8 path"),
        ])
        .current_dir(&root)
        .status()
        .expect("spawn compile");
    assert!(compile.success());

    let run = Command::new(vectorc())
        .args([
            "run",
            "-i",
            out.to_str().expect("utf-8 path"),
            "-e",
            "run",
            "-f",
            "100000",
            "-a",
            "40,2",
            "--expect",
            "42",
            "--wall-ms",
            "5000",
        ])
        .current_dir(&root)
        .status()
        .expect("spawn run --wall-ms");
    assert!(run.success(), "run with --wall-ms failed");
    let _ = std::fs::remove_file(&out);
}

#[test]
fn run_compiled_add_isolated() {
    let root = repo_root();
    let input = root.join("benchmarks/programs/add.vcir");
    let out = std::env::temp_dir().join(format!("vectorc-isolate-{}.wasm", std::process::id()));

    let compile = Command::new(vectorc())
        .args([
            "compile",
            "-i",
            input.to_str().expect("utf-8 path"),
            "-o",
            out.to_str().expect("utf-8 path"),
        ])
        .current_dir(&root)
        .status()
        .expect("spawn compile");
    assert!(compile.success());

    let run = Command::new(vectorc())
        .args([
            "run",
            "--isolate",
            "--isolate-timeout-ms",
            "60000",
            "-i",
            out.to_str().expect("utf-8 path"),
            "-e",
            "run",
            "-f",
            "100000",
            "-a",
            "40,2",
            "--expect",
            "42",
        ])
        .current_dir(&root)
        .status()
        .expect("spawn run --isolate");
    assert!(run.success(), "isolated run failed");
    let _ = std::fs::remove_file(&out);
}

#[test]
fn decode_z_wrong_length_rejected() {
    let root = repo_root();
    let zpath = std::env::temp_dir().join(format!("vectorc-z-bad-len-{}.json", std::process::id()));
    std::fs::write(&zpath, "[1.0, 2.0, 3.0]").expect("write short z JSON");
    let out = std::env::temp_dir().join(format!("vectorc-decode-bad-{}.vcir", std::process::id()));

    let output = Command::new(vectorc())
        .args([
            "decode-z",
            "-z",
            zpath.to_str().expect("utf-8 path"),
            "-o",
            out.to_str().expect("utf-8 path"),
            "--decoder",
            "golden",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn decode-z with wrong z length");

    let _ = std::fs::remove_file(&zpath);
    assert!(
        !output.status.success(),
        "decode-z should reject z.len() != 256: stdout={}, stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        combined.contains("256") || combined.contains("Z_CONTRACT"),
        "expected length contract error, got: {combined}"
    );
}

#[test]
fn decode_z_stub_errors() {
    let root = repo_root();
    let zpath = root.join("benchmarks/fixtures/z_zeros.json");
    let out = std::env::temp_dir().join(format!("vectorc-decode-stub-{}.vcir", std::process::id()));

    let output = Command::new(vectorc())
        .args([
            "decode-z",
            "-z",
            zpath.to_str().expect("utf-8 path"),
            "-o",
            out.to_str().expect("utf-8 path"),
            "--decoder",
            "stub",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn decode-z stub");

    assert!(
        !output.status.success(),
        "stub decoder should fail (stdout={}, stderr={})",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        combined.contains("StubLatentDecoder"),
        "expected stub message, got: {combined}"
    );
}

#[test]
fn decode_z_golden_then_run_wasm() {
    let root = repo_root();
    let zpath = root.join("benchmarks/fixtures/z_zeros.json");
    let vcir =
        std::env::temp_dir().join(format!("vectorc-decode-golden-{}.vcir", std::process::id()));
    let wasm =
        std::env::temp_dir().join(format!("vectorc-decode-golden-{}.wasm", std::process::id()));

    let decode = Command::new(vectorc())
        .args([
            "decode-z",
            "-z",
            zpath.to_str().expect("utf-8 path"),
            "-o",
            vcir.to_str().expect("utf-8 path"),
            "--wasm-out",
            wasm.to_str().expect("utf-8 path"),
            "--decoder",
            "golden",
        ])
        .current_dir(&root)
        .status()
        .expect("spawn decode-z golden");
    assert!(decode.success(), "decode-z golden failed");

    let run = Command::new(vectorc())
        .args([
            "run",
            "-i",
            wasm.to_str().expect("utf-8 path"),
            "-e",
            "run",
            "-f",
            "100000",
            "-a",
            "40,2",
            "--expect",
            "42",
        ])
        .current_dir(&root)
        .status()
        .expect("spawn run");
    assert!(run.success(), "run decoded wasm failed");
    let _ = std::fs::remove_file(&vcir);
    let _ = std::fs::remove_file(&wasm);
}

#[test]
fn validate_invalid_fixture_json() {
    let root = repo_root();
    let input = root.join("benchmarks/conformance/invalid/return_inside_block.vcir");
    let output = Command::new(vectorc())
        .args([
            "validate",
            "-i",
            input.to_str().expect("utf-8 path"),
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn validate");

    assert!(!output.status.success(), "invalid IR should fail validate");
    let report: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&output.stdout).trim())
            .expect("parse validate JSON");
    assert_eq!(report["ok"], false);
    let diags = report["diagnostics"].as_array().expect("diagnostics array");
    assert_eq!(diags[0]["code"], "VCIR_CTL001");
}

#[test]
fn fix_plan_invalid_fixture() {
    let root = repo_root();
    let input = root.join("benchmarks/conformance/invalid/return_inside_block.vcir");
    let output = Command::new(vectorc())
        .args([
            "fix",
            "-i",
            input.to_str().expect("utf-8 path"),
            "--plan",
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn fix --plan");

    assert!(!output.status.success());
    let report: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&output.stdout).trim())
            .expect("parse fix JSON");
    assert_eq!(report["ok"], false);
    let plans = report["plans"].as_array().expect("plans");
    assert_eq!(plans[0]["code"], "VCIR_CTL001");
    assert_eq!(plans[0]["repair_id"], "move-return-to-function-end");
}

#[test]
fn explain_ctl001_json() {
    let root = repo_root();
    let output = Command::new(vectorc())
        .args(["explain", "VCIR_CTL001", "--json"])
        .current_dir(&root)
        .output()
        .expect("spawn explain");

    assert!(output.status.success());
    let entry: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&output.stdout).trim())
            .expect("parse explain JSON");
    assert_eq!(entry["code"], "VCIR_CTL001");
    assert_eq!(entry["repair"]["id"], "move-return-to-function-end");
}

#[test]
fn explain_rejects_invalid_code_format() {
    let root = repo_root();
    let output = Command::new(vectorc())
        .args(["explain", "not-a-real-code", "--json"])
        .current_dir(&root)
        .output()
        .expect("spawn explain bad code");

    assert!(!output.status.success());
}

#[test]
fn skills_get_rejects_path_like_name() {
    let root = repo_root();
    let output = Command::new(vectorc())
        .args(["skills", "get", "../../../etc/passwd"])
        .current_dir(&root)
        .output()
        .expect("spawn skills get traversal");

    assert!(!output.status.success());
}

#[test]
fn skills_get_language() {
    let root = repo_root();
    let output = Command::new(vectorc())
        .args(["skills", "get", "language", "--json"])
        .current_dir(&root)
        .output()
        .expect("spawn skills get");

    assert!(output.status.success());
    let doc: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&output.stdout).trim())
            .expect("parse skill JSON");
    assert_eq!(doc["name"], "language");
    assert!(doc["body"].as_str().unwrap().contains("program_ir_version"));
}

#[test]
fn synthesize_add_spec() {
    let root = repo_root();
    let spec = root.join("benchmarks/manifests/add.json");
    let out = std::env::temp_dir().join(format!("vectorc-synth-{}.vcir", std::process::id()));

    let status = Command::new(vectorc())
        .args([
            "synthesize",
            "--spec",
            spec.to_str().expect("utf-8 path"),
            "--steps",
            "200",
            "--refiner-seed",
            "1",
            "-o",
            out.to_str().expect("utf-8 path"),
        ])
        .current_dir(&root)
        .status()
        .expect("spawn synthesize");

    assert!(status.success(), "synthesize failed");
    let raw = std::fs::read_to_string(&out).expect("read synthesized IR");
    let module: vc_ir::Module = serde_json::from_str(&raw).expect("parse synthesized IR");
    vc_ir::validate_module(&module).expect("synthesized IR validates");
    let _ = std::fs::remove_file(&out);
}

#[test]
fn check_invalid_fixture_reports_validation_code() {
    let root = repo_root();
    let input = root.join("benchmarks/conformance/invalid/return_inside_block.vcir");
    let manifest = root.join("benchmarks/manifests/add.json");
    let output = Command::new(vectorc())
        .args([
            "check",
            "-i",
            input.to_str().expect("utf-8 path"),
            "-m",
            manifest.to_str().expect("utf-8 path"),
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn check");

    assert!(!output.status.success());
    let summary: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&output.stdout).trim())
            .expect("parse check JSON");
    assert_eq!(summary["validation_code"], "VCIR_CTL001");
    assert_eq!(summary["validate_ok"], false);
}

#[test]
fn agent_repair_add_passes_one_step() {
    let root = repo_root();
    let input = root.join("benchmarks/programs/add.vcir");
    let manifest = root.join("benchmarks/manifests/add.json");
    let output = Command::new(vectorc())
        .args([
            "agent-repair",
            "-i",
            input.to_str().expect("utf-8 path"),
            "-m",
            manifest.to_str().expect("utf-8 path"),
            "--max-steps",
            "1",
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn agent-repair");

    assert!(
        output.status.success(),
        "agent-repair failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&output.stdout).trim())
            .expect("parse agent-repair JSON");
    assert_eq!(report["ok"], true);
    assert_eq!(report["steps"][0]["action"], "pass");
}

#[test]
fn agent_repair_invalid_reports_validation_code() {
    let root = repo_root();
    let input = root.join("benchmarks/conformance/invalid/return_inside_block.vcir");
    let manifest = root.join("benchmarks/manifests/add.json");
    let output = Command::new(vectorc())
        .args([
            "agent-repair",
            "-i",
            input.to_str().expect("utf-8 path"),
            "-m",
            manifest.to_str().expect("utf-8 path"),
            "--max-steps",
            "1",
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn agent-repair");

    assert!(!output.status.success());
    let report: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&output.stdout).trim())
            .expect("parse agent-repair JSON");
    assert_eq!(report["ok"], false);
    assert_eq!(report["steps"][0]["validation_code"], "VCIR_CTL001");
}

#[test]
fn eval_vectorbench_v1_selected_tasks() {
    let root = repo_root();
    let suite = root.join("benchmarks/vectorbench_v1/suite.json");
    let cases = [
        ("benchmarks/programs/max_i32.vcir", "max_i32"),
        ("benchmarks/programs/min_i32.vcir", "min_i32"),
        ("benchmarks/programs/abs_i32.vcir", "abs_i32"),
        ("benchmarks/programs/relu_i32.vcir", "relu_i32"),
        ("benchmarks/programs/is_even_i32.vcir", "is_even_i32"),
    ];
    for (prog, task) in cases {
        let output = Command::new(vectorc())
            .args([
                "eval",
                "-i",
                root.join(prog).to_str().expect("utf-8 path"),
                "--suite",
                suite.to_str().expect("utf-8 path"),
                "--task",
                task,
                "--json",
            ])
            .current_dir(&root)
            .output()
            .expect("spawn eval v1");
        assert!(
            output.status.success(),
            "eval v1 {task} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let summary: serde_json::Value =
            serde_json::from_str(String::from_utf8_lossy(&output.stdout).trim())
                .expect("parse eval v1 JSON");
        assert_eq!(summary["suite_id"], "vectorbench_v1");
        assert_eq!(summary["metrics"]["execute_rate"], 1.0);
    }

    // Regression: relative --suite path must resolve cleanly against repository root.
    let rel_out = Command::new(vectorc())
        .args([
            "eval",
            "-i",
            "benchmarks/programs/max_i32.vcir",
            "--suite",
            "benchmarks/vectorbench_v1/suite.json",
            "--task",
            "max_i32",
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn eval relative suite");
    assert!(
        rel_out.status.success(),
        "relative eval failed: {}",
        String::from_utf8_lossy(&rel_out.stderr)
    );
}

#[test]
fn serve_oracle_vocab_and_batch_tokens() {
    use std::io::Write;
    use std::process::Stdio;

    let root = repo_root();
    let mut child = Command::new(vectorc())
        .arg("serve-oracle")
        .current_dir(&root)
        .env("RUST_LOG", "warn")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn serve-oracle");

    {
        let stdin = child.stdin.as_mut().expect("stdin");
        writeln!(stdin, r#"{{"op":"vocab"}}"#).unwrap();
        // [local_get_0=3, local_get_1=4, i32_add=17, return=2]
        writeln!(
            stdin,
            r#"{{"op":"eval_tokens_batch","items":[{{"num_params":2,"tokens":[3,4,17,2],"cases":[{{"args":[40,2],"expect_i32":42}}]}}]}}"#
        )
        .unwrap();
    }

    let out = child.wait_with_output().expect("wait serve-oracle");
    assert!(out.status.success(), "serve-oracle exited non-zero");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "expected 2 NDJSON lines, got:\n{stdout}");

    let vocab_resp: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(vocab_resp["ok"], true);
    assert_eq!(vocab_resp["vocab_size"], vc_ir::tokens::VOCAB_SIZE);

    let batch_resp: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
    assert_eq!(batch_resp["ok"], true);
    assert_eq!(batch_resp["results"][0]["ok"], true);
    assert_eq!(batch_resp["results"][0]["execute_rate"], 1.0);
    assert_eq!(batch_resp["results"][0]["outputs"][0], 42);
}

#[test]
fn decode_z_safetensors_trained_model() {
    let root = repo_root();
    let weights = root.join("models/decoder_v1.safetensors");
    let suite = root.join("benchmarks/vectorbench_v1/suite.json");
    assert!(
        weights.is_file(),
        "missing trained model {}",
        weights.display()
    );

    let cases = [
        ("benchmarks/fixtures/z_add.json", "2", "add_i32"),
        ("benchmarks/fixtures/z_mul.json", "2", "mul_i32"),
        ("benchmarks/fixtures/z_max_i32.json", "2", "max_i32"),
        ("benchmarks/fixtures/z_relu_i32.json", "1", "relu_i32"),
        ("benchmarks/fixtures/z_const42.json", "0", "const42_i32"),
    ];

    for (z_rel, params, task_id) in cases {
        let z_path = root.join(z_rel);
        let out_vcir = std::env::temp_dir().join(format!(
            "vectorc-st-{}-{}.vcir",
            task_id,
            std::process::id()
        ));
        let out_wasm = std::env::temp_dir().join(format!(
            "vectorc-st-{}-{}.wasm",
            task_id,
            std::process::id()
        ));

        let dec = Command::new(vectorc())
            .args([
                "decode-z",
                "-z",
                z_path.to_str().expect("utf-8 path"),
                "-o",
                out_vcir.to_str().expect("utf-8 path"),
                "--wasm-out",
                out_wasm.to_str().expect("utf-8 path"),
                "--decoder",
                "safetensors",
                "--weights",
                weights.to_str().expect("utf-8 path"),
                "--params",
                params,
            ])
            .current_dir(&root)
            .output()
            .expect("spawn decode-z safetensors");
        assert!(
            dec.status.success(),
            "decode-z safetensors {task_id} failed: {}",
            String::from_utf8_lossy(&dec.stderr)
        );

        let eval = Command::new(vectorc())
            .args([
                "eval",
                "-i",
                out_vcir.to_str().expect("utf-8 path"),
                "--suite",
                suite.to_str().expect("utf-8 path"),
                "--task",
                task_id,
                "--json",
            ])
            .current_dir(&root)
            .output()
            .expect("spawn eval");
        assert!(
            eval.status.success(),
            "eval {task_id} failed: {}",
            String::from_utf8_lossy(&eval.stderr)
        );
        let summary: serde_json::Value =
            serde_json::from_str(String::from_utf8_lossy(&eval.stdout).trim()).unwrap();
        assert_eq!(summary["ok"], true);
        assert_eq!(summary["metrics"]["execute_rate"], 1.0);

        let _ = std::fs::remove_file(&out_vcir);
        let _ = std::fs::remove_file(&out_wasm);
    }
}

#[test]
fn decompile_and_pure_rust_synth_with_cegis() {
    let root = repo_root();
    let weights = root.join("models/decoder_v1.safetensors");
    let add_vcir = root.join("benchmarks/programs/add.vcir");

    // Lazy decompilation view
    let dec = Command::new(vectorc())
        .args([
            "decompile",
            "-i",
            add_vcir.to_str().expect("utf-8 path"),
            "--lang",
            "rust",
            "--optimize",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn decompile");
    assert!(dec.status.success());
    let stdout = String::from_utf8_lossy(&dec.stdout);
    assert!(stdout.contains("pub fn run(a: i32, b: i32) -> i32"));
    assert!(stdout.contains("wrapping_add"));

    // Zero-Python pure-Rust synth with inline --io + --ref-ir CEGIS + --decompile
    let relu_vcir = root.join("benchmarks/programs/relu_i32.vcir");
    let synth = Command::new(vectorc())
        .args([
            "synth",
            "--io",
            "-5->0; 0->0; 7->7; 42->42",
            "--weights",
            weights.to_str().expect("utf-8 path"),
            "--ref-ir",
            relu_vcir.to_str().expect("utf-8 path"),
            "--decompile",
            "expr",
            "--pop-size",
            "16",
            "--max-iters",
            "10",
            "--smc-particles",
            "8",
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn synth");
    assert!(
        synth.status.success(),
        "synth failed: {}",
        String::from_utf8_lossy(&synth.stderr)
    );
    let summary: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&synth.stdout).trim()).expect("synth json");
    assert_eq!(summary["ok"], true);
    assert_eq!(summary["solved_cases"], true);
    assert_eq!(summary["formal_equivalent"], true);
    let expr = summary["decompiled"].as_str().unwrap_or("");
    assert_ne!(expr, "");
}

#[test]
fn latent_dynamic_linking_cli_roundtrip() {
    let root = repo_root();
    let dir = std::env::temp_dir().join(format!("vc_cli_link_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let table_path = dir.join("builtin.vlst.json");
    let wasm_path = dir.join("hamming.wasm");

    // 1. vectorc link index --builtin
    let idx = Command::new(vectorc())
        .args([
            "link",
            "index",
            "--builtin",
            "--out",
            table_path.to_str().unwrap(),
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn link index");
    assert!(
        idx.status.success(),
        "link index failed: {}",
        String::from_utf8_lossy(&idx.stderr)
    );
    let idx_json: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&idx.stdout).trim()).unwrap();
    assert_eq!(idx_json["ok"], true);
    assert!(idx_json["total_symbols"].as_u64().unwrap() >= 24);

    // 2. vectorc link search --query
    let srch = Command::new(vectorc())
        .args([
            "link",
            "search",
            "--table",
            table_path.to_str().unwrap(),
            "--query",
            "count set bits popcnt",
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn link search");
    assert!(srch.status.success());
    let hits: Vec<serde_json::Value> =
        serde_json::from_str(String::from_utf8_lossy(&srch.stdout).trim()).unwrap();
    assert_eq!(hits[0]["name"], "popcnt");

    // 3. vectorc link inspect
    let insp = Command::new(vectorc())
        .args(["link", "inspect", "--table", table_path.to_str().unwrap()])
        .current_dir(&root)
        .output()
        .expect("spawn link inspect");
    assert!(insp.status.success());
    assert!(String::from_utf8_lossy(&insp.stdout).contains("std.bits::popcnt"));

    // 4. vectorc synth --link-builtin synthesizing Hamming distance = std.bits::popcnt(a ^ b)
    let syn = Command::new(vectorc())
        .args([
            "synth",
            "--link-builtin",
            "--io",
            "10,12->2; 15,0->4; 42,42->0; 255,15->4",
            "--decompile",
            "rust",
            "--wasm-out",
            wasm_path.to_str().unwrap(),
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn synth --link-builtin");
    assert!(
        syn.status.success(),
        "synth --link-builtin failed: {}",
        String::from_utf8_lossy(&syn.stderr)
    );
    let syn_json: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&syn.stdout).trim()).unwrap();
    assert_eq!(syn_json["ok"], true);
    assert!(syn_json["link_strategy"]
        .as_str()
        .unwrap_or("")
        .contains("popcnt"));
    assert!(syn_json["decompiled"]
        .as_str()
        .unwrap_or("")
        .contains("std_bits_popcnt"));

    // 5. vectorc run --link-builtin passes; without --link-builtin fails closed.
    let run_ok = Command::new(vectorc())
        .args([
            "run",
            "-i",
            wasm_path.to_str().unwrap(),
            "--link-builtin",
            "-a",
            "15,240",
            "--expect",
            "8",
        ])
        .current_dir(&root)
        .output()
        .expect("spawn run --link-builtin");
    assert!(
        run_ok.status.success(),
        "run --link-builtin failed: {}",
        String::from_utf8_lossy(&run_ok.stderr)
    );

    let run_denied = Command::new(vectorc())
        .args(["run", "-i", wasm_path.to_str().unwrap(), "-a", "15,240"])
        .current_dir(&root)
        .output()
        .expect("spawn run without host link");
    assert!(
        !run_denied.status.success(),
        "imported wasm must fail closed without --link / --link-builtin"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn verify_receipt_accepts_authentic_and_rejects_tampered_wasm() {
    let root = repo_root();
    let dir = std::env::temp_dir().join(format!("vc-cli-receipt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let key_path = dir.join("receipt.key");
    std::fs::write(&key_path, "00112233445566778899aabbccddeeff\n").expect("write key");
    let wasm_path = dir.join("add.wasm");
    let rec_path = dir.join("add.vcreceipt.json");
    let add_vcir = root.join("benchmarks/programs/add.vcir");

    let comp = Command::new(vectorc())
        .args([
            "compile",
            "-i",
            add_vcir.to_str().unwrap(),
            "-o",
            wasm_path.to_str().unwrap(),
        ])
        .current_dir(&root)
        .status()
        .expect("compile add");
    assert!(comp.success());

    let wasm = std::fs::read(&wasm_path).expect("read wasm");
    let ir_bytes = std::fs::read(&add_vcir).expect("read ir");
    let mut rec = vc_verify::VerificationReceipt {
        schema_version: vc_verify::RECEIPT_SCHEMA_VERSION,
        tool_version: env!("CARGO_PKG_VERSION").to_string(),
        timestamp_unix: 1_734_300_000,
        wasm_sha256: vc_verify::sha256_hex(&wasm),
        ir_sha256: vc_verify::sha256_hex(&ir_bytes),
        spec_ir_sha256: None,
        smt2_sha256: None,
        formal_equivalent: Some(true),
        solver: Some("z3".to_string()),
        cases_passed: 3,
        cases_total: 3,
        wasm_policy: vc_verify::ReceiptPolicy {
            allow_imports: false,
            allow_memory: false,
            fuel: 50_000,
        },
        hmac_sha256: None,
    };
    let key = vc_verify::resolve_receipt_key(Some(&key_path), false).expect("read key");
    rec.sign(&key).expect("sign");
    rec.save_json(&rec_path).expect("save receipt");

    let ok_out = Command::new(vectorc())
        .args([
            "verify-receipt",
            "--receipt",
            rec_path.to_str().unwrap(),
            "--wasm",
            wasm_path.to_str().unwrap(),
            "--key-file",
            key_path.to_str().unwrap(),
            "--json",
        ])
        .current_dir(&root)
        .output()
        .expect("verify-receipt");
    assert!(
        ok_out.status.success(),
        "verify-receipt failed: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );

    // Corrupt 1 byte in Wasm and ensure verify-receipt fails closed.
    let mut tampered_wasm = wasm;
    if let Some(last) = tampered_wasm.last_mut() {
        *last ^= 0x01;
    }
    std::fs::write(&wasm_path, &tampered_wasm).expect("write tampered");
    let bad_out = Command::new(vectorc())
        .args([
            "verify-receipt",
            "--receipt",
            rec_path.to_str().unwrap(),
            "--wasm",
            wasm_path.to_str().unwrap(),
            "--key-file",
            key_path.to_str().unwrap(),
        ])
        .current_dir(&root)
        .output()
        .expect("verify tampered receipt");
    assert!(!bad_out.status.success());

    let _ = std::fs::remove_dir_all(&dir);
}
