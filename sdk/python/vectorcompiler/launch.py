"""Launch AI coding agents wired to a local VectorCompiler HTTP runtime."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

DEFAULT_LATENT_MODEL = "vectorcompiler/local-latent"
DEFAULT_API_KEY = "vc-local"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787


@dataclass(frozen=True, slots=True)
class AgentPreset:
    """Configuration preset for launching an external coding agent."""

    name: str
    protocol: str
    command: tuple[str, ...]
    description: str


AGENT_PRESETS: dict[str, AgentPreset] = {
    "claude": AgentPreset(
        name="claude",
        protocol="anthropic",
        command=("claude",),
        description="Claude Code via Anthropic POST /v1/messages",
    ),
    "codex": AgentPreset(
        name="codex",
        protocol="openai",
        command=("codex",),
        description="OpenAI Codex CLI via POST /v1/chat/completions",
    ),
    "hermes": AgentPreset(
        name="hermes",
        protocol="openai",
        command=("hermes",),
        description="Hermes local agent via POST /v1/chat/completions",
    ),
    "aider": AgentPreset(
        name="aider",
        protocol="openai",
        command=("aider",),
        description="Aider via OpenAI-compatible POST /v1/chat/completions",
    ),
    "openai": AgentPreset(
        name="openai",
        protocol="openai",
        command=(),
        description="Generic OpenAI-compatible command (pass command after --)",
    ),
}


def normalize_server_url(base_url: str) -> str:
    """Normalize a server base URL by stripping trailing `/` and `/v1`."""
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[:-3]
    return cleaned.rstrip("/")


def get_agent_preset(agent: str) -> AgentPreset:
    """Return the preset for *agent* or raise KeyError with supported names."""
    key = agent.strip().lower()
    if key not in AGENT_PRESETS:
        supported = ", ".join(sorted(AGENT_PRESETS))
        raise KeyError(f"Unsupported agent preset {agent!r}; expected one of: {supported}")
    return AGENT_PRESETS[key]


def agent_env_overrides(
    agent: str,
    base_url: str,
    *,
    model: str = DEFAULT_LATENT_MODEL,
    api_key: str = DEFAULT_API_KEY,
) -> dict[str, str]:
    """Compute the environment variable overrides needed for *agent*."""
    preset = get_agent_preset(agent)
    root = normalize_server_url(base_url)
    openai_base = f"{root}/v1"

    env: dict[str, str] = {
        "VECTORCOMPILER_URL": root,
        "VECTORCOMPILER_MODEL": model,
    }
    if preset.protocol == "anthropic":
        env.update(
            {
                "ANTHROPIC_BASE_URL": root,
                "ANTHROPIC_API_KEY": api_key,
                "ANTHROPIC_AUTH_TOKEN": api_key,
                "ANTHROPIC_MODEL": model,
            }
        )
        return env

    env.update(
        {
            "OPENAI_BASE_URL": openai_base,
            "OPENAI_API_KEY": api_key,
            "OPENAI_MODEL": model,
        }
    )
    if preset.name == "hermes":
        env["HERMES_MODEL"] = model
    elif preset.name == "aider":
        env["OPENAI_API_BASE"] = openai_base
        env["AIDER_MODEL"] = f"openai/{model}"
    return env


def build_agent_launch_env(
    agent: str,
    base_url: str,
    *,
    model: str = DEFAULT_LATENT_MODEL,
    api_key: str = DEFAULT_API_KEY,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Merge *agent* environment overrides onto *base_env* (or ``os.environ``)."""
    merged = dict(os.environ if base_env is None else base_env)
    merged.update(agent_env_overrides(agent, base_url, model=model, api_key=api_key))
    return merged


def build_agent_command(agent: str, agent_args: Sequence[str] = ()) -> list[str]:
    """Resolve the full subprocess argv for *agent* and trailing arguments."""
    preset = get_agent_preset(agent)
    extra = list(agent_args)
    if extra[:1] == ["--"]:
        extra = extra[1:]
    if preset.command:
        return [*preset.command, *extra]
    return extra


def pick_free_port(host: str = DEFAULT_HOST) -> int:
    """Bind an ephemeral TCP port on *host* and return its port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def wait_for_server_health(
    url: str,
    *,
    proc: subprocess.Popen[bytes] | None = None,
    timeout_s: float = 120.0,
    poll_interval_s: float = 0.25,
) -> dict[str, object]:
    """Poll `{url}/health` until HTTP 200 JSON arrives, *proc* exits, or timeout."""
    health_url = f"{normalize_server_url(url)}/health"
    deadline = time.monotonic() + timeout_s
    last_error: Exception | None = None

    while time.monotonic() < deadline:
        if proc is not None:
            rc = proc.poll()
            if rc is not None:
                raise RuntimeError(f"vectorcompiler.server exited early with code {rc}")
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    if isinstance(payload, dict):
                        return payload
                    return {"status": "ok"}
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_error = exc
        time.sleep(poll_interval_s)

    raise TimeoutError(f"Timed out waiting for {health_url} ({last_error})")


def _terminate_process(proc: subprocess.Popen[bytes] | None) -> None:
    """Best-effort graceful termination followed by kill for a child server."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def _format_dry_run(
    agent: str, base_url: str, cmd: Sequence[str], env_vars: Mapping[str, str]
) -> str:
    """Render shell exports and command line for `--dry-run` inspection."""
    lines = [f"# Agent preset: {agent} -> {normalize_server_url(base_url)}"]
    for key in sorted(env_vars):
        lines.append(f"export {key}={shlex.quote(env_vars[key])}")
    if cmd:
        lines.append(shlex.join(cmd))
    else:
        lines.append(
            "# No command specified; pass a command after `--` (e.g. -- python my_agent.py)"
        )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vectorcompiler-launch",
        description="Launch an AI agent wired to a local VectorCompiler server.",
    )
    parser.add_argument(
        "agent", choices=sorted(AGENT_PRESETS), help="Agent CLI preset to configure"
    )
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--url", default=None, help="Existing VectorCompiler server URL")
    target.add_argument("--model-dir", default=None, help="Local MLX model directory to serve")
    parser.add_argument(
        "--host", default=DEFAULT_HOST, help="Server bind host when using --model-dir"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="Server bind port when using --model-dir (0 picks a free port)",
    )
    parser.add_argument(
        "--model", default=DEFAULT_LATENT_MODEL, help="Model ID exposed to the agent"
    )
    parser.add_argument("--api-key", default=DEFAULT_API_KEY, help="Local placeholder API key")
    parser.add_argument(
        "--auto-download", action="store_true", help="Auto-download release weights when serving"
    )
    parser.add_argument(
        "--route-mode",
        choices=("latent_only", "hybrid", "auto"),
        default="auto",
        help="Server routing mode (`auto` activates `hybrid` when `--upstream-url` is passed)",
    )
    parser.add_argument(
        "--upstream-url",
        default=None,
        help="Upstream OpenAI/Anthropic base URL when serving in hybrid mode",
    )
    parser.add_argument(
        "--upstream-api-key",
        default=None,
        help="Optional upstream API key forwarded by hybrid server",
    )
    parser.add_argument(
        "--upstream-model",
        default=None,
        help="Optional upstream model name override when forwarding",
    )
    parser.add_argument(
        "--startup-timeout", type=float, default=120.0, help="Seconds to wait for /health"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print exports and command without executing"
    )
    parser.add_argument(
        "agent_args",
        nargs="*",
        help="Arguments passed through to the agent CLI (use `--` before agent flags)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for launching coding agents with VectorCompiler."""
    parser = _build_parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        sep = raw.index("--")
        own_argv, passthrough = raw[:sep], raw[sep + 1 :]
    else:
        own_argv, passthrough = raw, []
    args = parser.parse_args(own_argv)

    if args.url is not None:
        base_url = normalize_server_url(args.url)
        port = args.port
    elif args.model_dir is not None:
        port = pick_free_port(args.host) if (args.port == 0 and not args.dry_run) else args.port
        base_url = f"http://{args.host}:{port}"
    else:
        base_url = f"http://{args.host}:{args.port}"
        port = args.port

    cmd = build_agent_command(args.agent, [*args.agent_args, *passthrough])
    overrides = agent_env_overrides(args.agent, base_url, model=args.model, api_key=args.api_key)

    if args.dry_run:
        print(_format_dry_run(args.agent, base_url, cmd, overrides))
        return 0

    if not cmd:
        print(
            "No command to run for preset 'openai'. Pass a command after `--`, "
            "or run with `--dry-run` to inspect environment variables.",
            file=sys.stderr,
        )
        return 2

    server_proc: subprocess.Popen[bytes] | None = None
    try:
        if args.model_dir is not None:
            server_cmd = [
                sys.executable,
                "-m",
                "vectorcompiler.server",
                "--model-dir",
                args.model_dir,
                "--host",
                args.host,
                "--port",
                str(port),
                "--route-mode",
                args.route_mode,
            ]
            if args.upstream_url is not None:
                server_cmd.extend(["--upstream-url", args.upstream_url])
            if args.upstream_api_key is not None:
                server_cmd.extend(["--upstream-api-key", args.upstream_api_key])
            if args.upstream_model is not None:
                server_cmd.extend(["--upstream-model", args.upstream_model])
            if args.auto_download:
                server_cmd.append("--auto-download")
            server_proc = subprocess.Popen(server_cmd, stdout=sys.stderr, stderr=sys.stderr)
            wait_for_server_health(base_url, proc=server_proc, timeout_s=args.startup_timeout)

        child_env = build_agent_launch_env(
            args.agent, base_url, model=args.model, api_key=args.api_key
        )
        try:
            completed = subprocess.run(cmd, env=child_env, check=False)
            return int(completed.returncode)
        except FileNotFoundError:
            print(
                f"Agent executable {cmd[0]!r} was not found on PATH.\n"
                f"Run with `--dry-run` to copy the environment exports for your shell.",
                file=sys.stderr,
            )
            return 127
    finally:
        _terminate_process(server_proc)


if __name__ == "__main__":
    raise SystemExit(main())
