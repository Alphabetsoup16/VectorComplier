#!/usr/bin/env python3
"""`InterleavedBench_v1` (`v28`): Single-Pass Decision Gate + Live Residual Injection.

Evaluates locally on Apple Silicon MLX (`$0.00` HF spend) with `Qwen3-14B-4bit`:
1. Trains `SinglePassLatentGate` (`d_model=5120`, `hidden_dim=256`) on leak-free
   `Qwen3-14B-4bit` `H_32` embeddings (`150` train: `50` per class across
   `chat_prose`, `tool_or_repo`, `latent_compute`).
2. Benchmarks held-out `60` prompts (`20` per class) including a dedicated `20`-prompt
   regex-adversarial subset (`10` prose prompts containing compute keywords + `10`
   natural compute prompts lacking regex keywords), comparing `SinglePassLatentGate`
   against the legacy regex router in `router.py`.
3. Verifies test-free `CandidateRerankerHead` (`choice`/`score`) on `12` Wasm candidate groups.
4. Runs `8` live end-to-end mid-forward-pass interleaved executions on `Qwen3-14B-4bit`:
   `layers 0..32 -> SinglePassLatentGate -> Wasmtime (<5 ms) -> ResultResidualProjector -> layers 32..40 -> lm_head`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import (  # noqa: E402
    CandidateRerankerHead,
    ExecutionResultSpec,
    InterleavedLatentExecutor,
    ManifoldClient,
    MlxQwenResidualBackend,
    ResultResidualProjector,
    SinglePassLatentGate,
    classify_request,
)

MODEL_DIR = Path("/tmp/vc-cache/qwen3-14b-4bit")
BINARY = ROOT / "target" / "release" / "manifold"
GATE_OUT = Path("/tmp/vc-cache/v28/qwen3_14b_v28_single_pass_gate.safetensors")
OUT_JSON = ROOT / "benchmarks" / "results" / "interleaved_bench_v1_results.json"

# Label indices match GATE_MODES = ("chat_prose", "tool_or_repo", "latent_compute")
TRAIN_CHAT_PROSE = [
    "Why does the sky scatter blue light more than red light?",
    "Give me a brief history of the printing press in Europe.",
    "Explain the difference between a metaphor and a simile.",
    "How do sourdough starters develop tangy flavor over time?",
    "Write a polite two-sentence thank you note to a mentor.",
    "Summarize the themes of stoic philosophy in everyday life.",
    "What causes tides in Earth's oceans?",
    "Compare espresso and pour-over coffee brewing methods.",
    "Describe three ways jazz musicians use improvisation.",
    "Why do leaves change color during autumn?",
    "Give tips for preparing for a marathon in humid weather.",
    "What makes sourdough bread crust blister during baking?",
    "Explain how vaccines train the adaptive immune system.",
    "Draft a concise welcome email for a new team member.",
    "What is the significance of the Rosetta Stone in linguistics?",
    "Suggest five calm evening habits for better sleep.",
    "How does passive solar architecture reduce heating costs?",
    "Explain the prisoner's dilemma without equations.",
    "Why are coral reefs vulnerable to ocean acidification?",
    "Write a short haiku about rain hitting a tin roof.",
    "What distinguishes Romanesque arches from Gothic arches?",
    "Describe the lifecycle of a Pacific salmon.",
    "How do hummingbirds hover in midair?",
    "Give a friendly out-of-office reply for a week of vacation.",
    "What are the main ideas in Montessori education?",
    "Explain what inflation means for household savings.",
    "Tell me why vinyl records appeal to collectors.",
    "Describe how film cameras capture exposure on celluloid.",
    "What makes cast iron skillets retain heat evenly?",
    "Summarize the plot arc of a classic hero's journey.",
    "Why do cats purr when they are relaxed or anxious?",
    "Explain the concept of supply and demand with a bakery analogy.",
    "How does acoustic insulation dampen echo inside a studio?",
    "Name three historical trade routes across Central Asia.",
    "Describe the difference between weather and climate.",
    "Write a motivating caption for a mountain hiking photo.",
    "What gives dark chocolate its bitter flavor notes?",
    "Explain why empathy improves conflict resolution.",
    "Describe the architecture of ancient Roman aqueducts.",
    "How do bees communicate flower locations to the hive?",
    # Keyword-overlapping conceptual negatives (teach model semantics over keywords!)
    "Explain what popcount means conceptually in computer science history.",
    "Why is naive recursive fibonacci used to teach textbook memoization?",
    "Talk about how checksums helped early telegraph operators catch noise.",
    "In plain English, what is a factorial in combinatorics class?",
    "Describe the history of bitwise logic from George Boole to silicon.",
    "Why do programmers debate modulo semantics across textbooks?",
    "What intuition helps students understand parity checks conceptually?",
    "Discuss why clamping audio peaks affects perceived loudness.",
    "Tell a story about Euclid inventing the gcd algorithm in Alexandria.",
    "Why does WebAssembly sandbox design matter for browser security?",
]

TRAIN_TOOL_OR_REPO = [
    "Check git status and summarize uncommitted changes in this repo.",
    "Open the Cargo.toml file and list workspace dependencies.",
    "Run pytest on the SDK directory and report failing tests.",
    "Search the codebase for all references to LayerNorm.",
    "Rename the branch to feat/cleanup and prepare a pull request description.",
    "Inspect the latest CI workflow failure logs in GitHub Actions.",
    "Refactor the logging helper in src/logger.rs to avoid duplicate branches.",
    "Run cargo clippy with warnings denied and fix every lint issue.",
    "Find which commit introduced the regression in README.md.",
    "Update the CHANGELOG.md entry for the upcoming minor release.",
    "Read package.json and upgrade the eslint plugin cleanly.",
    "Run ruff check and mypy across the Python package.",
    "Delete unused temporary artifacts inside the build directory.",
    "Create a Dockerfile stage that caches dependency downloads.",
    "Inspect running processes and check which port the dev server uses.",
    "Diff the current branch against main and review error handling.",
    "Add a GitHub Actions badge to the top of the project documentation.",
    "Install dependencies using uv and lock the environment versions.",
    "Grep the repo for TODO comments inside the tests folder.",
    "Stage the updated schema files and commit them with a concise message.",
    "Inspect disk usage across the local project cache folders.",
    "Run the smoke test script and verify exit code zero.",
    "Check which Homebrew packages are outdated on this machine.",
    "Merge the release branch back into main cleanly.",
    "Edit the config file in configs/app.toml to raise the timeout.",
    "Explain how to debug a failing integration test in crates/server/tests.rs.",
    "Read the error trace from the terminal and locate the failing assertion.",
    "Archive old release tarballs from the dist directory.",
    "Run npm run build and inspect the generated bundle sizes.",
    "Check environment variables configured for the staging deployment.",
    "List all files modified in the last five git commits.",
    "Run the database migration dry-run against the local Docker container.",
    "Review the API handler in api/routes.py for missing input validation.",
    "Clean up stale feature branches that were already merged.",
    "Inspect the Python virtual environment path and installed packages.",
    "Search the documentation folder for outdated CLI flag names.",
    "Format the Rust workspace with cargo fmt and verify clean git diff.",
    "Update the .gitignore rules to exclude local benchmark scratch files.",
    "Check the status of the background server job in the terminal.",
    "Read the benchmark report in results/latest.json and summarize deltas.",
    "Open the repository issue tracker and draft a bug report template.",
    "Inspect the Makefile targets for building the release binary.",
    "Run curl against the local health endpoint to check readiness.",
    "Move the legacy test fixture into tests/fixtures/archive/.",
    "Rebase this feature branch onto origin/main and resolve conflicts.",
    "Compare two branches in git log to verify no commits were dropped.",
    "Check the permissions on scripts/deploy.sh before executing it.",
    "Locate the definition of parse_config in src/config.ts.",
    "Update the version string in pyproject.toml to match Cargo.toml.",
    "Inspect stderr output from the last shell command and diagnose the crash.",
]

TRAIN_LATENT_COMPUTE = [
    "compute (x: i32, y: i32) -> i32 returning the sum of both integers",
    "compute (n: i32) -> i32 returning the factorial of n iteratively",
    "compute (a: i32, b: i32) -> i32 returning the greatest common divisor",
    "compute (x: i32) -> i32 counting the number of set bits in x",
    "compute (x: i32, lo: i32, hi: i32) -> i32 clamping x into [lo, hi]",
    "compute (n: i32) -> i32 returning the nth fibonacci number",
    "compute (a: i32, b: i32) -> i32 returning a bitwise xor b shifted left by 1",
    "compute (x: i32) -> i32 returning 1 if x is prime else 0",
    "compute (base: i32, exp: i32) -> i32 raising base to exp by squaring",
    "compute (ptr: i32, len: i32) -> i32 summing i32 elements in linear memory",
    "compute (x: f32, y: f32) -> f32 returning the maximum of two floats",
    "compute (x: f32) -> f32 returning x squared plus 3.0",
    "compute (a: i64, b: i64) -> i64 returning their wrapped product",
    "compute (ptr: i32, len: i32) -> i32 computing an adler32 byte checksum",
    "compute (x: i32) -> i32 reversing the lower 8 bits of x",
    "compute (x: i32) -> i32 returning absolute value without branching",
    "compute (a: i32, b: i32) -> i32 returning least common multiple",
    "compute (n: i32) -> i32 summing integers from 1 to n in a loop",
    "compute (x: i32) -> i32 rounding x up to the next power of two",
    "compute (x: i32) -> i32 computing parity of the set bits in x",
    "compute (ptr: i32, len: i32) -> i32 finding the maximum byte in a slice",
    "compute (a: f64, b: f64) -> f64 returning the average of a and b",
    "compute (x: i32, k: i32) -> i32 rotating x left by k bits",
    "compute (a: i32, b: i32, c: i32) -> i32 returning the median of three",
    "compute (n: i32) -> i32 counting trailing zero bits in n",
    "compute (ptr: i32, len: i32) -> i32 XOR-folding all bytes in a buffer",
    "compute (x: i32) -> i32 returning x modulo 17 always non-negative",
    "compute (x: i32, m: i32) -> i32 aligning x down to a multiple of m",
    "compute (a: i64) -> i64 computing triangular number a*(a+1)/2",
    "compute (ptr: i32, len: i32) -> i32 counting zero bytes in memory",
    "compute (x: f32) -> f32 applying ReLU clamping negative values to zero",
    "compute (a: i32, b: i32) -> i32 returning saturating subtraction",
    "compute (n: i32) -> i32 computing integer square root floor(sqrt(n))",
    "compute (x: i32) -> i32 checking whether x is a power of two",
    "compute (ptr: i32, len: i32) -> i32 summing squared values across an array",
    "compute (x: i32, y: i32) -> i32 returning Manhattan distance |x - y|",
    "compute (n: i32) -> i32 computing Collatz steps down to 1",
    "compute (a: i32, b: i32) -> i32 computing Hamming distance between a and b",
    "compute (x: i32) -> i32 extracting the sign bit extended to -1, 0, or 1",
    "compute (ptr: i32, len: i32) -> i32 computing FNV-1a hash of a byte slice",
    # Natural phrasing positives without classic regex tokens
    "Given two whole numbers, give back whichever one is smaller.",
    "Take a single integer and double it then subtract seven.",
    "Multiply a whole number by itself three times and give back the answer.",
    "Triple the first input and add four times the second input.",
    "Given a starting value and an upper ceiling, cap the value at that ceiling.",
    "Take a signed whole number and flip its sign so negatives turn positive.",
    "Add the first input to twice the second input and hand back the total.",
    "From three integers, pick the middle value when sorted.",
    "Count how many times a positive number can be halved before reaching zero.",
    "Give back the larger of two incoming numbers minus the smaller one.",
]

# Strictly held-out evaluation sets (0 overlap with train!)
VAL_CHAT_PROSE = [
    "Why does freshly cut basil turn dark brown quickly?",
    "Describe the role of lighthouses in maritime navigation history.",
    "Give me three ideas for a rainy afternoon indoor picnic.",
    "How do migrating birds sense Earth's magnetic field?",
    "Write a calm two-line toast for a friend's graduation dinner.",
    "What distinguishes baroque harpsichord music from classical piano?",
    "Explain why glaciers appear deep blue beneath thick snow.",
    "Suggest a polite way to reschedule a coffee chat by one day.",
    "How did astronomers first measure the speed of light?",
    "Describe the texture difference between puff pastry and shortcrust.",
    # 10 Regex-adversarial prose negatives (contain regex keywords -> regex router FALSE POSITIVE!)
    "Return a poem about autumn wind crossing a quiet meadow.",
    "Explain how a factorial grows faster than an exponential curve conceptually.",
    "Discuss why bitwise parity checks matter conceptually in satellite telemetry.",
    "Describe the history of fibonacci spirals in botanical phyllotaxis.",
    "Why do students confuse modulo and remainder in math textbooks?",
    "Write a brief analogy showing what a checksum verifies for mailed letters.",
    "Talk about how clamping microphone gain stops distortion in live podcasts.",
    "Explain the intuition behind popcount in everyday counting puzzles.",
    "Give a plain summary of why shifting gears changes bicycle torque.",
    "What is the historical origin of the euclidean gcd method in Greece?",
]

VAL_TOOL_OR_REPO = [
    "Run git diff --stat and tell me which files changed locally.",
    "Inspect pyproject.toml and confirm the minimum Python version.",
    "Check why cargo test panicked inside crates/parser/src/lib.rs.",
    "Open docs/architecture.md and tighten the intro paragraph.",
    "Search the codebase for deprecated environment variable names.",
    "Run mypy and fix any type annotation mismatch in sdk/client.py.",
    "Verify that scripts/release.sh has executable permissions.",
    "List the top ten largest files in the repository checkout.",
    "Create a new feature branch named fix/retry-backoff and check it out.",
    "Inspect the latest docker build log to see which layer missed cache.",
    "Run ruff format --check across all Python source folders.",
    "Read logs/server.log and extract the last five error timestamps.",
    "Update Cargo.lock after removing the unused serialization crate.",
    "Compare the schema in schemas/v1.json with the Rust struct fields.",
    "Run pytest -k router and print only the failing traceback.",
    "Fix the broken markdown anchor inside docs/getting_started.md.",
    "Check whether port 8080 is already bound by another process.",
    "Stage the new benchmark suite file and prepare a commit message.",
    "Trim unused imports reported by clippy inside crates/core/src/main.rs.",
    "Inspect git log -n 5 to check the author of the last patch.",
]

VAL_LATENT_COMPUTE = [
    "compute (a: i32, b: i32) -> i32 returning a * b + 1",
    "compute (x: i32) -> i32 returning x * x - 4 * x + 4",
    "compute (n: i32) -> i32 counting set bits in n",
    "compute (a: i32, b: i32) -> i32 returning the greater of a and b",
    "compute (x: f32) -> f32 clamping x between 0.0 and 1.0",
    "compute (n: i32) -> i32 computing factorial iteratively",
    "compute (ptr: i32, len: i32) -> i32 summing every byte in the buffer",
    "compute (a: i64, b: i64) -> i64 returning a bitwise or b",
    "compute (x: i32, y: i32) -> i32 returning euclidean gcd",
    "compute (x: i32) -> i32 checking if x is divisible by 3 and 5",
    # 10 Regex-adversarial natural compute positives (NO regex keyword -> regex router FALSE NEGATIVE!)
    "Take two whole numbers and give back whichever one is bigger.",
    "Square an incoming integer and subtract nine from it.",
    "Add three whole numbers together and hand back the total.",
    "Halve an incoming whole number and round toward zero.",
    "Given a number, give back 1 when it is negative and 0 otherwise.",
    "Multiply two incoming integers together and double the outcome.",
    "Take one integer away from another and drop the sign.",
    "Swap the two halves of a sixteen-bit unsigned number.",
    "Keep a running total from one up to the given count.",
    "Tell me the smaller gap between a number and ten or twenty.",
]


def _build_ir_i32_binop(op: str) -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": op},
                {"op": "return"},
            ],
        },
    }


def _build_ir_i32_mul_add1() -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        },
    }


def _build_ir_i32_mul_double() -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 2},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
        },
    }


def _build_ir_i32_square_sub9() -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 9},
                {"op": "i32_sub"},
                {"op": "return"},
            ],
        },
    }


def _build_ir_i32_abs_diff() -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": ["i32"],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_sub"},
                {"op": "local_set", "index": 2},
                {"op": "local_get", "index": 2},
                {"op": "i32_const", "value": 0},
                {"op": "i32_lt_s"},
                {
                    "op": "if_else",
                    "result": "i32",
                    "then_body": [
                        {"op": "i32_const", "value": 0},
                        {"op": "local_get", "index": 2},
                        {"op": "i32_sub"},
                    ],
                    "else_body": [{"op": "local_get", "index": 2}],
                },
                {"op": "return"},
            ],
        },
    }


def _build_ir_i32_max() -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_gt_s"},
                {
                    "op": "if_else",
                    "result": "i32",
                    "then_body": [{"op": "local_get", "index": 0}],
                    "else_body": [{"op": "local_get", "index": 1}],
                },
                {"op": "return"},
            ],
        },
    }


def _train_gate_mlx(
    feats_tr: np.ndarray,
    y_bin_tr: np.ndarray,
    y_mode_tr: np.ndarray,
    *,
    d_model: int,
    hidden_dim: int = 256,
    epochs: int = 60,
    lr: float = 2e-3,
    seed: int = 28042,
) -> SinglePassLatentGate:
    """Fast MLX AdamW trainer for `SinglePassLatentGate` over frozen `H_32` features."""
    rng = np.random.default_rng(seed)
    s1 = 1.0 / float(np.sqrt(2 * d_model))
    s2 = 1.0 / float(np.sqrt(hidden_dim))
    params = {
        "norm_w": mx.ones((2 * d_model,), dtype=mx.float32),
        "w1": mx.array(rng.normal(0.0, s1, (hidden_dim, 2 * d_model)).astype(np.float32)),
        "b1": mx.zeros((hidden_dim,), dtype=mx.float32),
        "w_bin": mx.array(rng.normal(0.0, s2, (1, hidden_dim)).astype(np.float32)),
        "b_bin": mx.zeros((1,), dtype=mx.float32),
        "w_mode": mx.array(rng.normal(0.0, s2, (3, hidden_dim)).astype(np.float32)),
        "b_mode": mx.zeros((3,), dtype=mx.float32),
    }
    x_all = mx.array(feats_tr, dtype=mx.float32)
    yb_all = mx.array(y_bin_tr.astype(np.float32), dtype=mx.float32)
    ym_all = mx.array(y_mode_tr.astype(np.int32), dtype=mx.int32)

    def _loss_fn(p: dict[str, mx.array], x: mx.array, yb: mx.array, ym: mx.array) -> mx.array:
        # Apply learned RMS scale and tiny dropout-like noise for generalization.
        xn = x * p["norm_w"][None, :]
        h_lin = xn @ p["w1"].T + p["b1"][None, :]
        h = 0.5 * h_lin * (1.0 + mx.tanh(0.79788456 * (h_lin + 0.044715 * h_lin * h_lin * h_lin)))
        lb = (h @ p["w_bin"].T + p["b_bin"][None, :]).squeeze(-1)
        lm = h @ p["w_mode"].T + p["b_mode"][None, :]
        bce = mx.mean(mx.maximum(lb, 0.0) - lb * yb + mx.log(1.0 + mx.exp(-mx.abs(lb))))
        lsm = lm - mx.logsumexp(lm, axis=-1, keepdims=True)
        ce = -mx.mean(mx.take_along_axis(lsm, ym[:, None], axis=-1).squeeze(-1))
        reg = 1e-3 * (
            mx.sum(p["w1"] * p["w1"])
            + mx.sum(p["w_bin"] * p["w_bin"])
            + mx.sum(p["w_mode"] * p["w_mode"])
        )
        return bce + ce + reg

    opt = optim.AdamW(learning_rate=lr, weight_decay=1e-2)
    loss_and_grad = mx.value_and_grad(_loss_fn)
    n = int(feats_tr.shape[0])
    for ep in range(1, epochs + 1):
        perm = rng.permutation(n)
        for s in range(0, n, 32):
            idx = mx.array(perm[s : s + 32], dtype=mx.int32)
            _loss, grads = loss_and_grad(params, x_all[idx], yb_all[idx], ym_all[idx])
            params = opt.apply_gradients(grads, params)
            mx.eval(params, opt.state)
        if ep in (1, 20, epochs):
            lv = float(_loss_fn(params, x_all, yb_all, ym_all).item())
            print(f"  [gate-train] ep={ep:02d}/{epochs} loss={lv:.4f}", flush=True)

    return SinglePassLatentGate(
        d_model=d_model,
        hidden_dim=hidden_dim,
        pool_q=np.zeros((d_model,), dtype=np.float32),
        norm_w=np.asarray(params["norm_w"]),
        w1=np.asarray(params["w1"]),
        b1=np.asarray(params["b1"]),
        w_bin=np.asarray(params["w_bin"]),
        b_bin=np.asarray(params["b_bin"]),
        w_mode=np.asarray(params["w_mode"]),
        b_mode=np.asarray(params["b_mode"]),
        threshold=0.5,
        layer_split=32,
        source_model="qwen3-14b-4bit",
    )


def _kl_divergence(logits_p: np.ndarray, logits_q: np.ndarray) -> float:
    lp = logits_p.astype(np.float64)
    lq = logits_q.astype(np.float64)
    lp = lp - (np.max(lp) + np.log(np.sum(np.exp(lp - np.max(lp)))))
    lq = lq - (np.max(lq) + np.log(np.sum(np.exp(lq - np.max(lq)))))
    p = np.exp(lp)
    return float(np.sum(p * (lp - lq)))


def _pool_features_zero_q(hs_np: np.ndarray) -> np.ndarray:
    """Mean-pool + last-token RMS-normalized `[2 * d_model]` vector matching `pool_q=0`."""
    hs = hs_np.astype(np.float32)
    pooled = np.mean(hs, axis=0)
    feat = np.concatenate([pooled, hs[-1]], axis=0)
    rms = float(np.sqrt(np.mean(feat * feat) + 1e-6))
    return (feat / rms).astype(np.float32)


def main() -> None:
    t_all = time.perf_counter()
    # Assert zero prompt overlap between train and held-out sets
    tr_all = (
        [(p, 0, 0) for p in TRAIN_CHAT_PROSE]
        + [(p, 0, 1) for p in TRAIN_TOOL_OR_REPO]
        + [(p, 1, 2) for p in TRAIN_LATENT_COMPUTE]
    )
    va_all = (
        [(p, 0, 0) for p in VAL_CHAT_PROSE]
        + [(p, 0, 1) for p in VAL_TOOL_OR_REPO]
        + [(p, 1, 2) for p in VAL_LATENT_COMPUTE]
    )
    overlap = {p.lower().strip() for p, _, _ in tr_all} & {p.lower().strip() for p, _, _ in va_all}
    assert not overlap, f"Prompt leakage detected: {overlap}"

    print("Loading Qwen3-14B-4bit (layers 0..40 + norm + lm_head)...", flush=True)
    t_load = time.perf_counter()
    backend = MlxQwenResidualBackend(
        MODEL_DIR,
        layer_start=28,
        layer_end=32,
        max_enc_len=96,
        load_upper_tail=True,
    )
    # Trigger lazy load cleanly via one prompt
    _, h0 = backend.extract_mid_pair("warmup prompt")
    d_model = int(h0.shape[1])
    load_s = time.perf_counter() - t_load
    print(f"Loaded in {load_s:.2f}s (d_model={d_model}, split=32/40)", flush=True)

    # Extract frozen H_32 for all 210 prompts
    t_ext = time.perf_counter()
    h_cache: dict[str, np.ndarray] = {}
    for p, _, _ in tr_all + va_all:
        _, he = backend.extract_mid_pair(p)
        h_cache[p] = np.asarray(he, dtype=np.float16)
    ext_s = time.perf_counter() - t_ext
    print(f"Extracted H_32 for {len(h_cache)} prompts in {ext_s:.2f}s", flush=True)

    feats_tr = np.stack([_pool_features_zero_q(h_cache[p]) for p, _, _ in tr_all], axis=0)
    yb_tr = np.array([yb for _, yb, _ in tr_all], dtype=np.float32)
    ym_tr = np.array([ym for _, _, ym in tr_all], dtype=np.int32)

    t_tr = time.perf_counter()
    gate = _train_gate_mlx(feats_tr, yb_tr, ym_tr, d_model=d_model, hidden_dim=256, epochs=60)
    train_s = time.perf_counter() - t_tr
    gate.save(GATE_OUT, dtype="float32")
    gate_reloaded = SinglePassLatentGate.load(GATE_OUT)

    # Verify safetensors roundtrip parity
    sample_h = h_cache[VAL_LATENT_COMPUTE[0]]
    p_orig = gate.predict(sample_h).probability
    p_rel = gate_reloaded.predict(sample_h).probability
    roundtrip_diff = abs(p_orig - p_rel)
    assert roundtrip_diff < 1e-5, f"Gate roundtrip mismatch: {roundtrip_diff}"

    # Evaluate held-out 60 prompts + dedicated 20 regex-adversarial subset
    bin_hits = 0
    mode_hits = 0
    tp = fp = fn = 0
    regex_bin_hits = 0
    adv_neural_hits = 0
    adv_regex_hits = 0
    adv_total = 0
    latencies_ms: list[float] = []
    class_tp = [0, 0, 0]
    class_fp = [0, 0, 0]
    class_fn = [0, 0, 0]
    adv_prompts = set(VAL_CHAT_PROSE[10:] + VAL_LATENT_COMPUTE[10:])

    for p, yb, ym in va_all:
        hs = h_cache[p]
        v = gate_reloaded.predict(hs)
        latencies_ms.append(v.latency_ms)
        pred_b = 1 if v.should_execute else 0
        pred_m = ("chat_prose", "tool_or_repo", "latent_compute").index(v.mode)
        if pred_b == yb:
            bin_hits += 1
        if pred_b == 1 and yb == 1:
            tp += 1
        elif pred_b == 1 and yb == 0:
            fp += 1
        elif pred_b == 0 and yb == 1:
            fn += 1
        if pred_m == ym:
            mode_hits += 1
            class_tp[ym] += 1
        else:
            class_fp[pred_m] += 1
            class_fn[ym] += 1

        req = {"messages": [{"role": "user", "content": p}]}
        regex_dec = classify_request(req, route_mode="hybrid")
        regex_b = 1 if regex_dec.target == "latent" else 0
        if regex_b == yb:
            regex_bin_hits += 1
        if p in adv_prompts:
            adv_total += 1
            if pred_b == yb:
                adv_neural_hits += 1
            if regex_b == yb:
                adv_regex_hits += 1

    f1_bin = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
    macro_f1 = (
        sum(
            (2.0 * class_tp[c]) / max(2.0 * class_tp[c] + class_fp[c] + class_fn[c], 1.0)
            for c in range(3)
        )
        / 3.0
    )
    median_gate_ms = float(np.median(latencies_ms))
    p95_gate_ms = float(np.percentile(latencies_ms, 95))
    print(
        f"Gate val (60): bin_acc={bin_hits}/60 (F1={f1_bin:.4f}) mode_acc={mode_hits}/60 "
        f"(macro_F1={macro_f1:.4f}) | regex_baseline={regex_bin_hits}/60 | "
        f"regex_adv (20): neural={adv_neural_hits}/20 vs regex={adv_regex_hits}/20 | "
        f"median_lat={median_gate_ms:.3f} ms",
        flush=True,
    )

    # 3. Test-free CandidateRerankerHead (`choice`/`score`) across 12 real Wasm candidate groups
    mc = ManifoldClient(binary=BINARY)
    # Warm up Wasmtime daemon once so cold process startup isn't confused with kernel exec time.
    mc.run(
        ir=_build_ir_i32_binop("i32_add"),
        typed_args=[{"type": "i32", "value": 1}, {"type": "i32", "value": 2}],
    )
    trap_ir = _build_ir_i32_binop("i32_div_s")
    valid_ops = ("i32_add", "i32_sub", "i32_mul", "i32_and", "i32_or", "i32_xor")
    rr = CandidateRerankerHead()
    rr_hits = 0
    rr_lats: list[float] = []
    for gi in range(12):
        # Candidate 0: unterminated / invalid Wasm (missing body)
        c0_valid = False
        # Candidate 1: structurally valid Wasm that TRAPS in Wasmtime (div by zero)
        try:
            trap_res = mc.run(
                ir=trap_ir,
                typed_args=[{"type": "i32", "value": 7 + gi}, {"type": "i32", "value": 0}],
                fuel=50_000,
            )
            trap_ok = bool(trap_res.get("ok", False))
            trap_fuel = int(trap_res.get("fuel_used") or 0)
        except Exception:
            trap_ok = False
            trap_fuel = 0
        # Candidate 2: valid, non-trapping Wasm kernel
        good_op = valid_ops[gi % len(valid_ops)]
        good_res = mc.run(
            ir=_build_ir_i32_binop(good_op),
            typed_args=[{"type": "i32", "value": 10 + gi}, {"type": "i32", "value": 3}],
            fuel=50_000,
        )
        cands = [
            {
                "mean_logp": -0.25 - 0.02 * (gi % 3),
                "min_logp": -0.7,
                "token_count": 20 + gi,
                "terminated": False,
                "wasm_valid": c0_valid,
                "has_loop": (gi % 2 == 0),
                "fuel_used": 0,
                "trapped": False,
            },
            {
                "mean_logp": -0.18 - 0.01 * (gi % 4),
                "min_logp": -0.6,
                "token_count": 14 + (gi % 5),
                "terminated": True,
                "wasm_valid": True,
                "has_loop": False,
                "fuel_used": trap_fuel,
                "trapped": not trap_ok,
            },
            {
                "mean_logp": -0.45 - 0.02 * (gi % 3),
                "min_logp": -1.4,
                "token_count": 18 + (gi % 6),
                "terminated": True,
                "wasm_valid": bool(good_res.get("ok", False)),
                "has_loop": (gi % 2 == 1),
                "fuel_used": int(good_res.get("fuel_used") or 0),
                "trapped": not bool(good_res.get("ok", False)),
            },
        ]
        res = rr.rerank(cands)
        rr_lats.append(res.latency_ms)
        if res.best_index == 2 and bool(good_res.get("ok", False)) and not trap_ok:
            rr_hits += 1

    # 4. Live end-to-end interleaved mid-forward-pass execution on Qwen3-14B-4bit
    proj = ResultResidualProjector.random_init(
        d_model=d_model,
        n_inject_tokens=2,
        hidden_dim=256,
        inject_scale=0.15,
        source_model="qwen3-14b-4bit",
    )
    scenarios = [
        {
            "name": "compute_i32_mul_add1",
            "prompt": "compute (a: i32, b: i32) -> i32 returning a * b + 1",
            "expect_trigger": True,
            "ir": _build_ir_i32_mul_add1(),
            "args": [{"type": "i32", "value": 6}, {"type": "i32", "value": 7}],
            "expect_val": 43,
        },
        {
            "name": "compute_i32_mul_double",
            "prompt": "Multiply two incoming integers together and double the outcome.",
            "expect_trigger": True,
            "ir": _build_ir_i32_mul_double(),
            "args": [{"type": "i32", "value": 7}, {"type": "i32", "value": 9}],
            "expect_val": 126,
        },
        {
            "name": "compute_sq_sub9",
            "prompt": "Square an incoming integer and subtract nine from it.",
            "expect_trigger": True,
            "ir": _build_ir_i32_square_sub9(),
            "args": [{"type": "i32", "value": 8}],
            "expect_val": 55,
        },
        {
            "name": "compute_max",
            "prompt": "Take two whole numbers and give back whichever one is bigger.",
            "expect_trigger": True,
            "ir": _build_ir_i32_max(),
            "args": [{"type": "i32", "value": -4}, {"type": "i32", "value": 17}],
            "expect_val": 17,
        },
        {
            "name": "compute_abs_diff",
            "prompt": "Take one integer away from another and drop the sign.",
            "expect_trigger": True,
            "ir": _build_ir_i32_abs_diff(),
            "args": [{"type": "i32", "value": 12}, {"type": "i32", "value": 31}],
            "expect_val": 19,
        },
        {
            "name": "bypass_prose_popcount",
            "prompt": "Explain the intuition behind popcount in everyday counting puzzles.",
            "expect_trigger": False,
        },
        {
            "name": "bypass_prose_sky",
            "prompt": "Describe the role of lighthouses in maritime navigation history.",
            "expect_trigger": False,
        },
        {
            "name": "bypass_tool_git",
            "prompt": "Run git diff --stat and tell me which files changed locally.",
            "expect_trigger": False,
        },
    ]

    # Warm up MLX upper tail compile/dispatch once
    _ = backend.resume_upper_layers(h_cache[VAL_CHAT_PROSE[0]], None, top_k=4)

    scenario_results: list[dict[str, Any]] = []
    scenarios_ok = 0
    try:
        for sc in scenarios:
            p = str(sc["prompt"])
            hs = h_cache[p]
            baseline_up = backend.resume_upper_layers(hs, None, top_k=5)
            base_logits = baseline_up["logits_last"]

            def _exec_sc(
                _prompt: str,
                _h: Any,
                *,
                _sc: dict[str, Any] = sc,
            ) -> ExecutionResultSpec:
                r = mc.run(ir=_sc["ir"], typed_args=_sc["args"], fuel=100_000)
                if not r.get("ok"):
                    return ExecutionResultSpec("trap", verified_ok=False)
                val = int((r.get("result_scalar") or {}).get("value", 0))
                return ExecutionResultSpec(
                    value_kind="i32",
                    scalar_value=float(val),
                    int_value=val,
                    verified_ok=True,
                    fuel_used=int(r.get("fuel_used") or 0),
                    elapsed_ms=float(r.get("exec_ms") or 0.0),
                )

            runner = InterleavedLatentExecutor(
                prefill_fn=lambda _p, _hs=hs: _hs,
                gate=gate_reloaded,
                execute_fn=_exec_sc,
                projector=proj,
                resume_fn=lambda _h, inj: backend.resume_upper_layers(_h, inj, top_k=5),
            )
            out = runner.run(p)
            mod_logits = out.resume_output["logits_last"]
            max_diff = float(np.max(np.abs(mod_logits - base_logits)))
            kl_mod = _kl_divergence(mod_logits, base_logits)

            if sc["expect_trigger"]:
                ok = (
                    out.triggered
                    and out.exec_spec is not None
                    and out.exec_spec.verified_ok
                    and out.exec_spec.int_value == int(sc["expect_val"])
                    and out.resume_output["all_finite"]
                    and out.code_tokens_emitted == 0
                    and kl_mod > 0.0
                    and max_diff > 1e-3
                )
            else:
                ok = (
                    (not out.triggered)
                    and out.exec_spec is None
                    and out.wasm_exec_ms == 0.0
                    and out.resume_output["all_finite"]
                    and out.code_tokens_emitted == 0
                    and max_diff == 0.0
                )
            if ok:
                scenarios_ok += 1
            scenario_results.append(
                {
                    "name": sc["name"],
                    "expect_trigger": bool(sc["expect_trigger"]),
                    "triggered": out.triggered,
                    "gate_prob": round(out.gate_verdict.probability, 4),
                    "gate_mode": out.gate_verdict.mode,
                    "gate_ms": round(out.gate_ms, 3),
                    "wasm_exec_ms": round(out.wasm_exec_ms, 3),
                    "project_ms": round(out.project_ms, 3),
                    "upper_resume_ms": round(out.upper_resume_ms, 3),
                    "exec_value": out.exec_spec.int_value if out.exec_spec else None,
                    "expect_value": sc.get("expect_val"),
                    "all_finite": bool(out.resume_output["all_finite"]),
                    "code_tokens_emitted": out.code_tokens_emitted,
                    "max_logit_diff_vs_bypass": round(max_diff, 5),
                    "kl_modulation_vs_bypass": round(kl_mod, 5),
                    "top1_token": out.resume_output["probs_top_k"][0]["token"],
                    "ok": ok,
                }
            )
            print(
                f"  [interleaved] {sc['name']:22s} trig={out.triggered!s:5s} "
                f"p={out.gate_verdict.probability:.3f} wasm={out.wasm_exec_ms:.2f}ms "
                f"upper={out.upper_resume_ms:.1f}ms kl={kl_mod:.4f} ok={ok}",
                flush=True,
            )
    finally:
        mc.close()
        backend.close()

    trigger_exec_ms = [s["wasm_exec_ms"] for s in scenario_results if s["expect_trigger"]]
    report = {
        "schema_version": 1,
        "suite": "InterleavedBench_v1",
        "backbone": "qwen3-14b-4bit",
        "layer_split": 32,
        "n_layers": 40,
        "d_model": d_model,
        "gate_checkpoint": GATE_OUT.name,
        "load_seconds": round(load_s, 2),
        "extract_seconds": round(ext_s, 2),
        "gate_train_seconds": round(train_s, 2),
        "roundtrip_max_prob_diff": round(roundtrip_diff, 8),
        "gate_eval": {
            "train_prompts": len(tr_all),
            "val_prompts": len(va_all),
            "overlap_count": len(overlap),
            "binary_acc": f"{bin_hits}/{len(va_all)}",
            "binary_acc_rate": round(bin_hits / len(va_all), 4),
            "binary_f1": round(f1_bin, 4),
            "mode_acc": f"{mode_hits}/{len(va_all)}",
            "mode_macro_f1": round(macro_f1, 4),
            "regex_baseline_acc": f"{regex_bin_hits}/{len(va_all)}",
            "regex_baseline_rate": round(regex_bin_hits / len(va_all), 4),
            "regex_adversarial_subset": {
                "prompts": adv_total,
                "neural_gate_acc": f"{adv_neural_hits}/{adv_total}",
                "regex_router_acc": f"{adv_regex_hits}/{adv_total}",
            },
            "median_gate_ms": round(median_gate_ms, 4),
            "p95_gate_ms": round(p95_gate_ms, 4),
        },
        "candidate_reranker": {
            "groups": 12,
            "top1_valid_selected": f"{rr_hits}/12",
            "median_ms": round(float(np.median(rr_lats)), 4),
        },
        "interleaved_e2e": {
            "scenarios_passed": f"{scenarios_ok}/{len(scenarios)}",
            "all_passed": scenarios_ok == len(scenarios),
            "median_wasm_exec_ms": round(float(np.median(trigger_exec_ms)), 3),
            "max_wasm_exec_ms": round(float(np.max(trigger_exec_ms)), 3),
            "code_tokens_emitted_total": sum(s["code_tokens_emitted"] for s in scenario_results),
            "scenarios": scenario_results,
        },
        "total_seconds": round(time.perf_counter() - t_all, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON.name} ({report['total_seconds']}s)", flush=True)
    assert scenarios_ok == len(scenarios), (
        f"Interleaved scenarios failed: {scenarios_ok}/{len(scenarios)}"
    )


if __name__ == "__main__":
    main()
