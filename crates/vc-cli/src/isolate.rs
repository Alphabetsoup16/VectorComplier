//! Subprocess isolation (`--isolate`) for untrusted Wasm execution.
//!
//! Only this module uses narrow `#[allow(unsafe_code)]` for POSIX process-group setup (`setpgid`)
//! and termination (`kill(-pgid, SIGKILL)`); the rest of `vc-cli` obeys `#![forbid(unsafe_code)]`.

use anyhow::{Context, Result};
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command as ProcessCommand, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

/// Copy validated Wasm bytes into a fresh temp file and spawn `vectorc run` without `--isolate`
/// so compilation and invocation stay out-of-process with hard wall-clock termination.
pub fn run_isolated_subprocess(
    wasm_bytes: &[u8],
    export: &str,
    fuel: u64,
    args: &[i32],
    expect: Option<i32>,
    isolate_timeout_ms: u64,
    max_wall_ms: Option<u64>,
) -> Result<ExitStatus> {
    struct TmpFile(PathBuf);
    impl Drop for TmpFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    let tmp_path = std::env::temp_dir().join(format!(
        "vectorc-isolate-{}-{}.wasm",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .with_context(|| format!("create isolated wasm {}", tmp_path.display()))?;
    let tmp = TmpFile(tmp_path);
    let written = file.write_all(wasm_bytes);
    drop(file);
    written.with_context(|| format!("write isolated wasm {}", tmp.0.display()))?;

    let exe = std::env::current_exe().context("resolve current executable for isolate")?;
    let mut cmd = ProcessCommand::new(&exe);
    cmd.arg("run");
    cmd.arg("-i").arg(&tmp.0);
    cmd.arg("-e").arg(export);
    cmd.arg("-f").arg(fuel.to_string());
    if !args.is_empty() {
        cmd.arg("-a").arg(
            args.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    if let Some(e) = expect {
        cmd.arg("--expect").arg(e.to_string());
    }
    if let Some(ms) = max_wall_ms {
        cmd.arg("--wall-ms").arg(ms.to_string());
    }
    cmd.env_remove("VECTORC_RUN_ARGS_JSON");
    cmd.stdin(Stdio::inherit());
    cmd.stdout(Stdio::inherit());
    cmd.stderr(Stdio::inherit());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: `pre_exec` runs between `fork` and `exec` in the child; `libc::setpgid(0, 0)` is
        // async-signal-safe and places the child into its own process group so timeout cleanup can
        // terminate the child subtree cleanly.
        #[allow(unsafe_code)]
        unsafe {
            cmd.pre_exec(|| {
                if libc::setpgid(0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawn `{}` run (isolate)", exe.display()))?;

    wait_child_wall_clock(&mut child, Duration::from_millis(isolate_timeout_ms))
}

fn wait_child_wall_clock(child: &mut std::process::Child, timeout: Duration) -> Result<ExitStatus> {
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait().context("poll isolated subprocess")? {
            return Ok(status);
        }
        if start.elapsed() >= timeout {
            terminate_isolated_child(child)?;
            anyhow::bail!(
                "isolated subprocess exceeded wall-clock timeout ({timeout:?}); child was terminated"
            );
        }
        thread::sleep(Duration::from_millis(10));
    }
}

fn terminate_isolated_child(child: &mut std::process::Child) -> Result<()> {
    #[cfg(unix)]
    {
        let pid = child.id();
        if let Some(pgid) = libc::pid_t::try_from(pid).ok().filter(|&p| p > 0) {
            // SAFETY: `pgid` is verified > 0 from `Child::id()`, so `-pgid < -1` targets only
            // the child's own process group created via `setpgid(0, 0)`.
            #[allow(unsafe_code)]
            let rc = unsafe { libc::kill(-pgid, libc::SIGKILL) };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                tracing::warn!(%pid, %err, "kill(-pgid, SIGKILL) failed; falling back to child.kill()");
                child
                    .kill()
                    .context("kill isolated subprocess after timeout")?;
            }
        } else {
            child
                .kill()
                .context("kill isolated subprocess after timeout")?;
        }
    }
    #[cfg(not(unix))]
    {
        child
            .kill()
            .context("kill isolated subprocess after timeout")?;
    }
    let _ = child.wait();
    Ok(())
}
