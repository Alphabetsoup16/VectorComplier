"""Hybrid OpenAI/Anthropic request routing, Rattle-style verdict assumptions, and upstream forwarding."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from ._contracts import z3_proven

if TYPE_CHECKING:
    from .latent_gate import SinglePassLatentGate

_CONTRACT_VALUE_KEYS = (
    "param_types",
    "result_type",
    "typed_cases",
    "slice_params",
    "memory_pages",
    "locals",
    "slice_input",
)
_CONTRACT_BOOL_KEYS = ("emit_component", "verify_component")

_REPO_OR_CHAT_RE = re.compile(
    r"\b("
    r"git|repo|repository|directory|folder|commit|branch|pull request|merge|"
    r"readme|changelog|cargo|pytest|ruff|mypy|npm|pip|brew|docker|bazel|"
    r"bash|shell|terminal|explain|summarize|review|refactor|architecture|"
    r"edit file|read file|search the codebase|fix this file|run command"
    r")\b|"
    r"(?:[A-Za-z0-9_.-]+/(?:[A-Za-z0-9_.-]+)+)|"
    r"\.(?:py|rs|ts|tsx|js|jsx|md|toml|json|ya?ml|sh)\b",
    re.IGNORECASE,
)

_KERNEL_SPEC_RE = re.compile(
    r"\b("
    r"return|compute|calculate|implement|write a (?:function|wasm|kernel)|"
    r"sum|product|diff|quotient|modulo|remainder|factorial|fibonacci|"
    r"gcd|lcm|popcount|count bits|parity|bit|bitwise|xor|shift|mask|"
    r"clamp|abs|max|min|square|cube|prime|power|slice|array|buffer|bytes?|"
    r"i32|i64|u32|u8|f32|f64|loop|while|wasm|checksum|adler|crc|prefix sum"
    r")\b|->",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """Routing outcome selecting either local latent Wasm compilation or upstream LLM."""

    target: Literal["latent", "upstream"]
    reason: str
    extracted_prompt: str


def extract_last_user_prompt(messages: Any) -> str:
    """Extract the latest non-empty user text prompt from OpenAI or Anthropic `messages`."""
    if not isinstance(messages, list):
        raise ValueError("`messages` must be a non-empty list")
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
            if isinstance(content, list):
                parts = [
                    str(item.get("text", ""))
                    for item in content
                    if isinstance(item, dict) and item.get("type") in ("text", "input_text")
                ]
                joined = "\n".join(p for p in parts if p.strip()).strip()
                if joined:
                    return joined
    raise ValueError("`messages` must contain a user message with non-empty text")


def _try_extract_last_user_prompt(messages: Any) -> str:
    try:
        return extract_last_user_prompt(messages)
    except ValueError:
        return ""


def _has_tool_use_turn(req: Mapping[str, Any]) -> bool:
    if req.get("tools") or req.get("tool_choice"):
        return True
    messages = req.get("messages")
    if not isinstance(messages, list):
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "tool" or msg.get("tool_calls") or msg.get("function_call"):
            return True
        content = msg.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") in (
                    "tool_use",
                    "tool_result",
                    "server_tool_use",
                ):
                    return True
    return False


def _has_explicit_contract(req: Mapping[str, Any]) -> bool:
    if any(req.get(k) is not None for k in _CONTRACT_VALUE_KEYS):
        return True
    return any(bool(req.get(k)) for k in _CONTRACT_BOOL_KEYS)


def classify_request(
    req: Mapping[str, Any],
    *,
    route_mode: str = "latent_only",
    headers: Mapping[str, str] | None = None,
    neural_gate: SinglePassLatentGate | None = None,
    hidden_states: Any | None = None,
) -> RouteDecision:
    """Decide whether a request goes to the local latent compiler or upstream LLM."""
    mode = route_mode.strip().lower()
    if mode not in ("latent_only", "hybrid", "auto"):
        raise ValueError(
            f"Unsupported route_mode {route_mode!r}; expected latent_only, hybrid, auto"
        )

    prompt = _try_extract_last_user_prompt(req.get("messages"))
    if headers:
        for k, v in headers.items():
            if k.lower() == "x-vectorcompiler-route":
                override = v.strip().lower()
                if override == "latent":
                    return RouteDecision("latent", "header_override_latent", prompt)
                if override == "upstream":
                    return RouteDecision("upstream", "header_override_upstream", prompt)

    if mode != "hybrid":
        return RouteDecision("latent", "route_mode_latent_only", prompt)

    if _has_tool_use_turn(req):
        return RouteDecision("upstream", "tool_use_turn", prompt)

    if _has_explicit_contract(req):
        return RouteDecision("latent", "explicit_contract", prompt)

    if neural_gate is not None and hidden_states is not None:
        verdict = neural_gate.predict(hidden_states)
        reason = f"neural_gate_{verdict.mode}(p={verdict.probability:.3f})"
        return RouteDecision("latent" if verdict.should_execute else "upstream", reason, prompt)

    messages = req.get("messages")
    n_msgs = len(messages) if isinstance(messages, list) else 0
    if (
        prompt
        and n_msgs <= 2
        and len(prompt) <= 800
        and not _REPO_OR_CHAT_RE.search(prompt)
        and _KERNEL_SPEC_RE.search(prompt)
    ):
        return RouteDecision("latent", "kernel_spec_detected", prompt)

    return RouteDecision("upstream", "general_chat_or_repo_task", prompt)


def _format_import_axiom(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        mod = str(item.get("module") or "").strip()
        name = str(item.get("name") or "").strip()
        if mod and name:
            return f"{mod}.{name}"
        if name or mod:
            return name or mod
    return str(item)


def build_verdict_assumptions(
    res: Mapping[str, Any],
    *,
    typed_cases: Sequence[Any] | None = None,
    imports: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Build explicit Rattle-style TCB, verification tier, and foreign axiom metadata."""
    has_cases = bool(typed_cases)
    ok = bool(res.get("ok"))
    formal_eq = res.get("formal_equivalent")
    solved_cases = res.get("solved_cases")

    if not ok or formal_eq is False or res.get("equivalent") is False:
        tier = "failed"
    elif z3_proven(res):
        tier = "formally_proven_z3"
    elif has_cases and solved_cases:
        tier = "verified_cases_bounded"
    elif ok and not has_cases:
        tier = "valid_wasm_unverified_zero_shot"
    else:
        tier = "failed"

    axiom_list: list[str] = []
    seen_axioms: set[str] = set()
    raw_imports: list[Any] = list(imports) if imports else []
    mod = res.get("module")
    if isinstance(mod, dict) and isinstance(mod.get("imports"), list):
        raw_imports.extend(mod["imports"])
    for item in raw_imports:
        formatted = _format_import_axiom(item)
        if formatted and formatted not in seen_axioms:
            seen_axioms.add(formatted)
            axiom_list.append(formatted)

    cases_passed = int(res.get("cases_passed") or 0)
    cases_total = int(res.get("cases_total") or (len(typed_cases) if typed_cases else 0))
    return {
        "tier": tier,
        "structural_valid_wasm": bool(ok and res.get("wasm_bytes")),
        "z3_formal_equivalent": formal_eq if formal_eq is not True or z3_proven(res) else None,
        "cases_passed": cases_passed,
        "cases_total": cases_total,
        "solved_cases": solved_cases,
        "host_import_axioms": axiom_list,
        "resource_bounds": {"fuel_bounded": True, "memory_bounded": True},
        "anti_gaming": True,
    }


class UpstreamForwarder:
    """HTTP/SSE pass-through proxy forwarding non-latent turns to an OpenAI or Anthropic upstream."""

    def __init__(
        self,
        upstream_url: str,
        *,
        api_key: str | None = None,
        model_override: str | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self.upstream_url = upstream_url.strip().rstrip("/")
        self.api_key = api_key
        self.model_override = model_override
        self.timeout_s = float(timeout_s)

    def target_url(self, path_with_query: str) -> str:
        """Resolve *path_with_query* against `upstream_url` without duplicating `/v1`."""
        suffix = path_with_query if path_with_query.startswith("/") else f"/{path_with_query}"
        if self.upstream_url.endswith("/v1") and suffix.startswith("/v1/"):
            suffix = suffix[3:]
        return f"{self.upstream_url}{suffix}"

    def _prepare_body(self, raw_body: bytes) -> bytes:
        if not self.model_override:
            return raw_body
        try:
            parsed = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return raw_body
        if isinstance(parsed, dict):
            parsed["model"] = self.model_override
            return json.dumps(parsed).encode("utf-8")
        return raw_body

    def _prepare_headers(
        self, path_with_query: str, incoming_headers: Mapping[str, str]
    ) -> dict[str, str]:
        path_only = path_with_query.split("?", 1)[0]
        is_anthropic = path_only.startswith("/v1/messages")
        out: dict[str, str] = {"Content-Type": "application/json"}
        for h_key in (
            "anthropic-version",
            "anthropic-beta",
            "accept",
            "x-api-key",
            "authorization",
        ):
            for k, v in incoming_headers.items():
                if k.lower() == h_key:
                    out[k] = v
                    break
        if self.api_key:
            if is_anthropic:
                out["x-api-key"] = self.api_key
                out.setdefault("anthropic-version", "2023-06-01")
            else:
                out["Authorization"] = f"Bearer {self.api_key}"
        elif is_anthropic:
            out.setdefault("anthropic-version", "2023-06-01")
        return out

    def forward_stream(
        self,
        path_with_query: str,
        raw_body: bytes,
        incoming_headers: Mapping[str, str],
        on_response: Callable[[int, str, Any], None],
    ) -> None:
        """Forward a request to upstream and invoke `on_response(status, content_type, stream)`."""
        url = self.target_url(path_with_query)
        body = self._prepare_body(raw_body)
        hdrs = self._prepare_headers(path_with_query, incoming_headers)
        req = urllib.request.Request(url, data=body, headers=hdrs, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                ctype = resp.headers.get("Content-Type", "application/json")
                on_response(int(resp.status), ctype, resp)
        except urllib.error.HTTPError as err:
            ctype = (
                err.headers.get("Content-Type", "application/json")
                if err.headers
                else "application/json"
            )
            on_response(int(err.code), ctype, err)
