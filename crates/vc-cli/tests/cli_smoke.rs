//! Smoke tests for the 10 focused `vectorc` commands (compile / digest / inspect / validate / run / bench / check / eval / serve-oracle / gen-corpus).

use std::fs;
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
    for key in ["execute_rate", "validate_rate", "compile_rate"] {
        assert_eq!(summary["metrics"][key], 1.0);
    }
    assert!(summary["tasks"]
        .as_object()
        .unwrap()
        .values()
        .all(|task| task["ok"] == true));
}

#[test]
fn duplicate_suite_ids_fail_before_filtering() {
    let path = std::env::temp_dir().join(format!("vc-suite-{}.json", std::process::id()));
    for manifests in [["add", "mul"], ["mul", "add"]] {
        let tasks = manifests
            .map(|name| serde_json::json!({"task_id":"same","manifest":format!("{name}.json")}));
        std::fs::write(
            &path,
            serde_json::json!({"schema_version":1,"suite_id":"duplicate","tasks":tasks})
                .to_string(),
        )
        .unwrap();
        for filter in [None, Some("same"), Some("missing")] {
            let mut cmd = Command::new(vectorc());
            cmd.current_dir(repo_root())
                .args([
                    "eval",
                    "-i",
                    "benchmarks/programs/add.vcir",
                    "--json",
                    "--suite",
                ])
                .arg(&path);
            if let Some(id) = filter {
                cmd.args(["--task", id]);
            }
            let out = cmd.output().unwrap();
            assert!(!out.status.success());
            assert!(String::from_utf8_lossy(&out.stderr).contains("duplicate task_id"));
        }
    }
    std::fs::remove_file(path).unwrap();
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
fn isolated_run_cleans_up_temp_wasm_on_success_and_failure() {
    struct TestDir(PathBuf);
    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    let root = repo_root();
    let input = root.join("benchmarks/programs/add.vcir");
    let temp_path =
        std::env::temp_dir().join(format!("vectorc-isolation-test-{}", std::process::id()));
    fs::create_dir(&temp_path).expect("create test directory");
    let temp = TestDir(temp_path);
    let out = temp.0.join("add.wasm");

    let compile = Command::new(vectorc())
        .arg("compile")
        .arg("-i")
        .arg(input)
        .arg("-o")
        .arg(&out)
        .current_dir(&root)
        .status()
        .expect("spawn compile");
    assert!(compile.success());

    for (expect, fuel, exit_code, error) in [
        ("42", "100000", 0, ""),
        ("41", "100000", 1, "expected 41, got 42"),
        ("42", "0", 1, "all fuel consumed by WebAssembly"),
    ] {
        let run = Command::new(vectorc())
            .args(["run", "--isolate", "--isolate-timeout-ms", "60000", "-i"])
            .arg(&out)
            .args(["-e", "run", "-f", fuel, "-a", "40,2", "--expect", expect])
            .env("TMPDIR", &temp.0)
            .env("TMP", &temp.0)
            .env("TEMP", &temp.0)
            .env_remove("VECTORC_RUN_ARGS_JSON")
            .current_dir(&root)
            .output()
            .expect("spawn isolated run");
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert_eq!(run.status.code(), Some(exit_code), "{stderr}");
        if exit_code == 0 {
            assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "42");
        } else {
            assert!(stderr.contains(error), "{stderr}");
        }

        let files = fs::read_dir(&temp.0)
            .expect("list isolated working directory")
            .map(|entry| entry.expect("read test directory entry").path())
            .collect::<Vec<_>>();
        assert_eq!(files.as_slice(), std::slice::from_ref(&out), "{stderr}");
    }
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
fn gen_corpus_typed_mode_produces_five_balanced_categories() {
    let root = repo_root();
    let out_dir = std::env::temp_dir().join(format!("vc-typed-smoke-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    let out = Command::new(vectorc())
        .args([
            "gen-corpus",
            "--mode",
            "typed",
            "--target",
            "200",
            "--seed",
            "77",
            "-o",
            out_dir.to_str().expect("utf-8 path"),
        ])
        .current_dir(&root)
        .output()
        .expect("spawn gen-corpus typed");
    assert!(
        out.status.success(),
        "gen-corpus --mode typed failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let man: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out_dir.join("manifest.json")).expect("read manifest"),
    )
    .expect("parse manifest");
    assert_eq!(man["mode"], "typed");
    assert!(man["total_unique_programs"].as_u64().unwrap_or(0) >= 150);
    let cats = man["by_category"].as_object().expect("by_category object");
    for cat in [
        "i32_core",
        "typed_i64",
        "typed_f32",
        "memory_i32",
        "loop_i32",
    ] {
        assert!(
            cats.get(cat)
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0)
                > 0,
            "missing category `{cat}` in typed smoke corpus: {cats:?}"
        );
    }
    let _ = std::fs::remove_dir_all(&out_dir);
}
