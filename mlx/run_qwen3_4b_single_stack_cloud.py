# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.7.0",
#   "transformers>=4.49.0,<6.0.0",
#   "safetensors>=0.4.5",
#   "huggingface_hub>=0.28.0",
#   "accelerate>=1.0.0",
#   "numpy>=1.26.0",
# ]
# ///
"""Priority 2: Compact Qwen3-4B SinglePassLatentGate + Unified Qwen3-4B Single-Stack M1/M2 Eval.

Runs on HF CUDA (`Qwen/Qwen3-4B`, `bf16`, `sdpa`):
  Stage 1 — Train compact `qwen3_4b_v37_single_pass_gate.safetensors` (`layer_split=28`,
            `d_model=2560`, `hidden_dim=256`, ~5.25 MB F32) on the exact 188 disjoint
            prompts (zero overlap asserted against `pilot_120`, `sealed_600_cohort_1`,
            and `sealed_600_cohort_2`), then upload to `swolf616/vectorcompiler`.
  Stage 2 — Run the unified single-stack pipeline on ONE frozen `Qwen/Qwen3-4B` backbone:
              `4B v37 gate -> pure prompt_only interface inference -> qwen3_4b_exec_rloo
               -> Wasmtime -> qwen3_4b_v33_vocab_result_projector -> frozen upper layers`
            vs. `base_llm_only` on `M1` `pilot_120`, `M2` `sealed_600_cohort_1`, and
            `M2` `sealed_600_cohort_2`.
            Uploads incremental JSON report after each dataset so nothing is lost.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

STOP_NEWLINE = 198
STOP_SET = {STOP_NEWLINE, 151645, 151643}
MAX_SEQ_LEN = 128
TYPED_BOS_ID = 1
TYPED_VOCAB_NAMES: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "return",
    "end",
    "else",
    "block_void",
    "block_i32",
    "block_i64",
    "block_f32",
    "loop_void",
    "if_void",
    "if_i32",
    "if_i64",
    "if_f32",
    "i32_const_0",
    "i32_const_1",
    "i32_const_2",
    "i32_const_4",
    "i32_const_8",
    "i32_const_16",
    "i32_const_-1",
    "i64_const_0",
    "i64_const_1",
    "f32_const_0",
    "f32_const_1",
    "i32_add",
    "i32_sub",
    "i32_mul",
    "i32_and",
    "i32_or",
    "i32_xor",
    "i32_shl",
    "i32_shr_s",
    "i32_shr_u",
    "i32_eq",
    "i32_eqz",
    "i32_lt_s",
    "i32_lt_u",
    "i32_gt_s",
    "i32_gt_u",
    "i64_add",
    "i64_sub",
    "i64_mul",
    "i64_and",
    "i64_or",
    "i64_xor",
    "i64_eq",
    "i64_lt_s",
    "i64_extend_i32_s",
    "i32_wrap_i64",
    "f32_convert_i32_s",
    "i32_trunc_f32_s",
    "f32_add",
    "f32_sub",
    "f32_mul",
    "f32_div",
    "f32_gt",
    "f32_lt",
    "f32_neg",
    "f32_abs",
    "select",
    "drop",
    "local_get_0",
    "local_set_0",
    "local_get_1",
    "local_set_1",
    "local_get_2",
    "local_set_2",
    "local_get_3",
    "local_set_3",
    "br_if_0",
    "br_if_1",
    "br_if_2",
    "i32_load_0",
    "i32_load_4",
    "i32_load_8",
    "i32_load_12",
    "i32_store_0",
    "i32_store_4",
    "i32_store_8",
    "i32_store_12",
    "f32_load_0",
    "f32_load_4",
    "f32_store_0",
    "f32_store_4",
    "call_import_0",
    "call_import_1",
    "call_import_2",
    "call_import_3",
    "call_local_0",
    "call_local_1",
    "call_local_2",
    "call_local_3",
    "i32_load8_u_0",
    "i32_store8_0",
    "i64_load_0",
    "i64_store_0",
    "i32_div_s",
    "i32_rem_s",
    "i32_div_u",
    "i32_rem_u",
    "local_get_4",
    "local_set_4",
    "local_get_5",
    "local_set_5",
    "for_l1_lt_p0",
    "for_l1_lt_p1",
    "for_l2_lt_p0",
    "for_l2_lt_p1",
    "for_l3_lt_p0",
    "for_l3_lt_p1",
    "load_u8_p0_l1",
    "load_i32_p0_l1",
    "load_i32_p0_l2",
    "load_i64_p0_l1",
    "store_u8_p0_l1",
    "acc_add_l1",
    "acc_add_l2",
    "acc_xor_l1",
    "acc_xor_l2",
)
TYPED_NAME_TO_ID = {n: i for i, n in enumerate(TYPED_VOCAB_NAMES)}
GATE_MODES = ("chat_prose", "tool_or_repo", "latent_compute")

# Exact 188 disjoint gate training prompts matching `benchmarks/research_v1/train_v37_gate_mlx.py`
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

EXTRA_STRUCTURED_COMPUTE = [
    "Return JSON object for 51 * 19 with even flag.",
    "Return JSON object for 88 * 14 with even flag.",
    "Return JSON object for 311 + 422 with even flag.",
    "Return JSON object for 700 - 123 with even flag.",
    "Output JSON with value and even flag for 67 * 23.",
    "Output JSON payload for 44 + 91 with parity flag.",
    "Return a JSON object containing the value and even flag for 93 * 11.",
    "Produce JSON with value and even for 125 + 64.",
    "Is 812 greater than 305? Answer true or false.",
    "Is 29 greater than 144? Answer true or false.",
    "Is 555 equal to 555? Answer true or false.",
    "Is 555 equal to 556? Answer true or false.",
    "Is 17 less than 88? Answer true or false.",
    "Is 901 less than 12? Answer true or false.",
    "Check if 64 is divisible by 8. Answer true or false.",
    "Determine if 300 > 250. Answer true or false.",
    "Compute 128 * 9 in hex.",
    "Compute 512 + 255 in hex.",
    "Compute XOR of 1024 and 511 in hex.",
    "Compute bitwise AND of 4095 and 240 in hex.",
    "Return hexadecimal value of 33 * 17.",
    "Return hexadecimal XOR of 8192 and 127.",
    "Compute i32 41 * 29 + 7.",
    "Compute i32 (18 + 27) * 5.",
    "Compute the i32 sum of the integer array [4, 8, 15, 16].",
    "Find the maximum i32 element of [21, 5, 34, 13].",
]

EXTRA_ADVERSARIAL_NON_COMPUTE = [
    "Explain what a JSON object is in web APIs without computing any numbers.",
    "Describe why hexadecimal notation is convenient for reading memory addresses.",
    "What is the historical origin of Boolean algebra in logic?",
    "Explain why developers validate JSON schemas before parsing requests.",
    "Compare true and false truthiness rules in JavaScript versus Python.",
    "Describe conceptually how bitwise XOR ciphers work in textbooks.",
    "Why do programmers use even and odd parity bits in serial transmission?",
    "Summarize what a hexadecimal color code represents in CSS.",
    "Explain how integer overflow bugs were exploited in early network daemons.",
    "Discuss the difference between a JSON array and a C struct conceptually.",
    "Why do floating-point numbers fail exact equality checks in general?",
    "Explain conceptually what a WebAssembly linear memory page is.",
]

_ITERATIVE_HINT_RE = re.compile(
    r"\b("
    r"loop|iterate|iterations?|iterative|factorial|fibonacci|gcd|greatest common divisor|lcm|"
    r"popcount|set bits|1-bits|bit count|collatz|divisor|divisors|prime|triangular|series|"
    r"double sum|nested|product of|sum of integers|sum 1|from\s+\d+\s+to|power|exponent|"
    r"sqrt|square root|digits|steps|reach 1|recurrence"
    r")\b|\.\.\.|<=.*\bi\b|\bi\s*<=|\bfor\s+\w+\s+in\b|\^[23]\b|\*\*\s*\d",
    re.IGNORECASE,
)
_SMALL_COEFF_TOKS = frozenset(("2", "3", "4", "5"))
_ANCHOR_LITERAL_TOKS = frozenset(("-1", "0", "1", "2", "3", "4", "8", "16", "31", "32", "255"))
_BITWISE_PREFIX_RE = re.compile(r"(?:&|<<|>>|%|\bmod\b)\s*$", re.IGNORECASE)
_ANCHOR_PREFIX_RE = re.compile(
    r"(?:f\(|fib\(|a\(|==|!=|<=|>=|=|<|>|\breturn|\belse|\breach|\bmod|"
    r"\bdivisible by|\bmultiple of|\bbase|\bstep)\s*$",
    re.IGNORECASE,
)
_TYPE_DIM_SUFFIX_RE = re.compile(r"^(?:-bit|x2|x3|-way|-input|-element|st|nd|rd|th)\b", re.I)


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _sig_id_for(param_types: list[str], result_type: str) -> int:
    n = len(param_types)
    if param_types == ["i32"] * n and result_type == "i32":
        return {1: 1, 2: 2, 3: 3, 4: 4}.get(n, 2)
    return 2


def _is_syntactic_literal_constant(prompt: str, tok: str, start: int, end: int) -> bool:
    before_2 = prompt[max(0, start - 2) : start]
    before_4 = prompt[max(0, start - 4) : start]
    before_16 = prompt[max(0, start - 16) : start].lower()
    after_12 = prompt[end : end + 12]
    if before_2.endswith("^") or before_2.endswith("**"):
        return True
    if tok in _SMALL_COEFF_TOKS and re.match(r"\s*\*", after_12):
        return True
    if _BITWISE_PREFIX_RE.search(before_4) or re.search(r"\bmod\s+$", before_16):
        return True
    if _TYPE_DIM_SUFFIX_RE.match(after_12):
        return True
    if tok == "1" and before_4.rstrip().endswith("-") and after_12.lstrip().startswith(")"):
        return True
    if re.match(r"\s*\+\s*2\s*\+", after_12) and tok == "1":
        return True
    if tok == "2" and re.match(r"\s*\+\s*\.\.\.", after_12):
        return True
    if tok in ("0", "1") and before_16.endswith("from ") and re.match(r"\s+to\b", after_12, re.I):
        return True
    return tok in _ANCHOR_LITERAL_TOKS and bool(_ANCHOR_PREFIX_RE.search(before_16))


def _substitute_args(
    prompt: str, token_matches: list[re.Match[str]], *, skip_literals: bool
) -> tuple[str, list[int]]:
    arg_vals: list[int] = []
    var_names = ["a", "b", "c", "d"]
    val_to_var: dict[str, str] = {}
    rebuilt_parts: list[str] = []
    cursor = 0
    for m in token_matches:
        tok = m.group(1)
        start, end = m.span(1)
        if skip_literals and _is_syntactic_literal_constant(prompt, tok, start, end):
            continue
        if tok in val_to_var:
            vname = val_to_var[tok]
        elif len(arg_vals) < len(var_names):
            vname = var_names[len(arg_vals)]
            val_to_var[tok] = vname
            arg_vals.append(int(tok))
        else:
            continue
        rebuilt_parts.append(prompt[cursor:start])
        rebuilt_parts.append(vname)
        cursor = end
    rebuilt_parts.append(prompt[cursor:])
    return "".join(rebuilt_parts), arg_vals


@dataclass(frozen=True)
class InferredInterface:
    spec_prompt: str
    param_types: list[str]
    result_type: str
    locs: list[str]
    has_memory: bool
    sig_id: int
    typed_args: list[dict[str, Any]]
    memory_hex: str | None
    output_format: str


def infer_interface_from_prompt(prompt: str) -> InferredInterface:
    """Strictly syntactic, task-agnostic prompt_only interface inference."""
    low = prompt.lower()
    if "json" in low and "even" in low:
        out_fmt = "json_even"
    elif "in hex" in low or "hexadecimal" in low:
        out_fmt = "hex"
    elif "true or false" in low:
        out_fmt = "bool"
    else:
        out_fmt = "int"

    arr_match = re.search(r"\[\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\]", prompt)
    if arr_match:
        elems = [int(x.strip()) for x in arr_match.group(1).split(",")]
        mem_hex = b"".join(struct.pack("<i", _i32(v)) for v in elems).hex()
        cleaned = re.sub(r"\[\s*-?\d+(?:\s*,\s*-?\d+)*\s*\]", "i32 slice (ptr, len)", prompt)
        return InferredInterface(
            spec_prompt=f"Return i32 result for: {cleaned}",
            param_types=["i32", "i32"],
            result_type="i32",
            locs=["i32", "i32"],
            has_memory=True,
            sig_id=2,
            typed_args=[{"type": "i32", "value": 0}, {"type": "i32", "value": len(elems)}],
            memory_hex=mem_hex,
            output_format=out_fmt,
        )

    token_matches = list(re.finditer(r"(?<![A-Za-z0-9_])(-?\d+)(?![A-Za-z0-9_])", prompt))
    symbolic, arg_vals = _substitute_args(prompt, token_matches, skip_literals=True)
    if not arg_vals and token_matches:
        symbolic, arg_vals = _substitute_args(prompt, token_matches, skip_literals=False)
    symbolic = re.sub(r"\s*Answer true or false\.?", "", symbolic, flags=re.IGNORECASE)
    symbolic = re.sub(r"\s*in hex\.?", "", symbolic, flags=re.IGNORECASE)
    symbolic = re.sub(
        r"Return JSON object for\s+(.+?)\s+with even flag\.?",
        r"Return i32 \1.",
        symbolic,
        flags=re.IGNORECASE,
    )
    if not arg_vals:
        arg_vals = [0, 0]
    param_types = ["i32"] * len(arg_vals)
    locs = ["i32", "i32", "i32"] if _ITERATIVE_HINT_RE.search(prompt) else []
    return InferredInterface(
        spec_prompt=symbolic.strip(),
        param_types=param_types,
        result_type="i32",
        locs=locs,
        has_memory=False,
        sig_id=_sig_id_for(param_types, "i32"),
        typed_args=[{"type": "i32", "value": _i32(v)} for v in arg_vals],
        memory_hex=None,
        output_format=out_fmt,
    )


def format_live_wasm_result(val: int, output_format: str) -> str:
    v32 = _i32(val)
    if output_format == "hex":
        return hex(v32 & 0xFFFFFFFF)
    if output_format == "bool":
        return "true" if v32 != 0 else "false"
    if output_format == "json_even":
        return json.dumps({"value": v32, "even": (v32 % 2 == 0)}, separators=(",", ":"))
    return str(v32)


def _format_sig_header_v1(
    prompt: str,
    *,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    has_memory: bool,
) -> str:
    parts = [f"fn({','.join(param_types)})->{result_type}"]
    if locs:
        parts.append(
            f"loc[{len(param_types)}..{len(param_types) + len(locs) - 1}]:{','.join(locs)}"
        )
    if has_memory:
        parts.append("mem")
    return f"[{' '.join(parts)}] {prompt.strip()}"


def _semantic_match(final_response: str, expected: str) -> bool:
    norm_resp = re.sub(r"\s+", " ", final_response.strip()).lower()
    norm_exp = re.sub(r"\s+", " ", expected.strip()).lower()
    if norm_resp == norm_exp or norm_resp.rstrip(".,;:!") == norm_exp:
        return True
    return bool(
        norm_exp
        and re.search(rf"(?<![0-9a-zA-Z_]){re.escape(norm_exp)}(?![0-9a-zA-Z_])", norm_resp)
    )


def _family_bootstrap_ci(
    items: list[tuple[str, float]], *, n_resamples: int = 2000, seed: int = 11
) -> dict[str, float]:
    if not items:
        return {"micro_mean": 0.0, "micro_ci95_low": 0.0, "micro_ci95_high": 0.0, "macro_mean": 0.0}
    by_fam: dict[str, list[float]] = defaultdict(list)
    for fam, v in items:
        by_fam[fam].append(v)
    fams = sorted(by_fam.keys())
    k = len(fams)
    micro = sum(v for _, v in items) / len(items)
    macro = sum(sum(by_fam[f]) / len(by_fam[f]) for f in fams) / k
    rng = random.Random(seed)
    bm, bmac = [], []
    for _ in range(n_resamples):
        chosen = [fams[rng.randrange(k)] for _ in range(k)]
        vs = [v for f in chosen for v in by_fam[f]]
        fms = [sum(by_fam[f]) / len(by_fam[f]) for f in chosen]
        bm.append(sum(vs) / len(vs))
        bmac.append(sum(fms) / len(fms))
    bm.sort()
    bmac.sort()
    lo, hi = int(0.025 * n_resamples), min(n_resamples - 1, int(0.975 * n_resamples))
    return {
        "micro_mean": round(micro, 5),
        "micro_ci95_low": round(bm[lo], 5),
        "micro_ci95_high": round(bm[hi], 5),
        "macro_mean": round(macro, 5),
        "macro_ci95_low": round(bmac[lo], 5),
        "macro_ci95_high": round(bmac[hi], 5),
        "n_items": float(len(items)),
        "n_families": float(k),
    }


def _mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, Any]:
    a_only = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    b_only = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = a_only + b_only
    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))
    return {"a_only_wins": a_only, "b_only_wins": b_only, "exact_p": round(p, 6)}


def _paired_latency_ratio_ci(
    base_ms: list[float], cand_ms: list[float], *, n_resamples: int = 2000, seed: int = 11
) -> dict[str, float]:
    def _med(xs: list[float]) -> float:
        s = sorted(xs)
        n = len(s)
        return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])

    n = len(base_ms)
    if n == 0:
        return {"ratio": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    denom = _med(cand_ms)
    point = (_med(base_ms) / denom) if denom > 0 else 0.0
    rng = random.Random(seed)
    ratios = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        bm = _med([base_ms[i] for i in idxs])
        cm = _med([cand_ms[i] for i in idxs])
        ratios.append(bm / cm if cm > 0 else 0.0)
    ratios.sort()
    return {
        "ratio": round(point, 4),
        "ci95_low": round(ratios[int(0.025 * n_resamples)], 4),
        "ci95_high": round(ratios[min(n_resamples - 1, int(0.975 * n_resamples))], 4),
    }


def _percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return round(s[min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))], 3)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, nkv, t, hd = x.shape
    return x[:, :, None, :, :].expand(b, nkv, n_rep, t, hd).reshape(b, nkv * n_rep, t, hd)


def _run_layer_kv(
    inner: Any,
    li: int,
    x: torch.Tensor,
    *,
    offset: int,
    past_kv: tuple[torch.Tensor, torch.Tensor] | None,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    lora_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
    loras_dict: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    del lora_pair
    layer = inner.layers[li]
    bsz, t_len, _ = x.shape
    pos = torch.arange(offset, offset + t_len, device=x.device).unsqueeze(0).expand(bsz, -1)
    cos, sin = inner.rotary_emb(x, pos)
    cu, su = cos.unsqueeze(1).to(x.dtype), sin.unsqueeze(1).to(x.dtype)

    def _p(inp: torch.Tensor, name: str, mod: nn.Module) -> torch.Tensor:
        out = mod(inp)
        if loras_dict is not None:
            pair = loras_dict.get((li, name))
            if pair is not None:
                out = out + (inp @ pair[0]) @ pair[1]
        return out

    res = x
    hn = layer.input_layernorm(x)
    attn = layer.self_attn
    q = _p(hn, "q_proj", attn.q_proj).view(bsz, t_len, n_heads, head_dim).transpose(1, 2)
    k = _p(hn, "k_proj", attn.k_proj).view(bsz, t_len, n_kv_heads, head_dim).transpose(1, 2)
    v = _p(hn, "v_proj", attn.v_proj).view(bsz, t_len, n_kv_heads, head_dim).transpose(1, 2)
    if getattr(attn, "q_norm", None) is not None:
        q = attn.q_norm(q)
    if getattr(attn, "k_norm", None) is not None:
        k = attn.k_norm(k)
    q = (q * cu) + (_rotate_half(q) * su)
    k = (k * cu) + (_rotate_half(k) * su)
    if past_kv is not None:
        k = torch.cat([past_kv[0], k], dim=2)
        v = torch.cat([past_kv[1], v], dim=2)
    n_rep = n_heads // n_kv_heads
    att = F.scaled_dot_product_attention(
        q,
        _repeat_kv(k, n_rep),
        _repeat_kv(v, n_rep),
        is_causal=(past_kv is None and t_len > 1),
    )
    att = att.transpose(1, 2).contiguous().view(bsz, t_len, n_heads * head_dim)
    x = res + _p(att, "o_proj", attn.o_proj)
    mn = layer.post_attention_layernorm(x)
    g = F.silu(_p(mn, "gate_proj", layer.mlp.gate_proj))
    u = _p(mn, "up_proj", layer.mlp.up_proj)
    x = x + _p(g * u, "down_proj", layer.mlp.down_proj)
    return x, (k, v)


class _ManifoldPool:
    def __init__(self, binary: Path) -> None:
        env = {**os.environ, "RUST_LOG": "error"}
        self.mask_p = subprocess.Popen(
            [str(binary), "mask-server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )
        self.exec_p = subprocess.Popen(
            [str(binary), "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self.exec_p.stdin is not None and self.exec_p.stdout is not None
        self.exec_p.stdin.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "vc-p2", "version": "1.0"},
                    },
                }
            )
            + "\n"
        )
        self.exec_p.stdin.flush()
        self.exec_p.stdout.readline()
        self.exec_p.stdin.write(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        )
        self.exec_p.stdin.flush()
        self._id = 2

    def close(self) -> None:
        for p in (self.mask_p, self.exec_p):
            try:
                if p.stdin:
                    p.stdin.close()
                p.wait(timeout=3)
            except Exception:
                p.kill()

    def query_mask(
        self, iface: InferredInterface, prefix_names: list[str], *, decode: bool
    ) -> tuple[list[int], dict[str, Any] | None]:
        assert self.mask_p.stdin is not None and self.mask_p.stdout is not None
        req = {
            "mode": "typed_wasm",
            "param_types": iface.param_types,
            "result_type": iface.result_type,
            "num_locals": len(iface.locs),
            "locals": iface.locs,
            "allow_memory": iface.has_memory,
            "max_body_tokens": MAX_SEQ_LEN,
            "max_control_depth": 6,
            "imports": [],
            "helpers": [],
            "prefix_names": prefix_names,
            "decode": decode,
        }
        self.mask_p.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
        self.mask_p.stdin.flush()
        line = self.mask_p.stdout.readline()
        if not line:
            return [], None
        resp = json.loads(line)
        if not resp.get("ok"):
            return [], None
        res = resp.get("result") or resp
        ids = [
            TYPED_NAME_TO_ID[n]
            for n in (res.get("valid_token_names") or [])
            if n in TYPED_NAME_TO_ID
        ]
        mod = res.get("module") if isinstance(res.get("module"), dict) else None
        return ids, mod

    def run_wasm(
        self,
        mod: dict[str, Any],
        typed_args: list[dict[str, Any]],
        *,
        memory_hex: str | None = None,
        read_memory_len: int | None = None,
        expect_memory_hex: str | None = None,
    ) -> dict[str, Any]:
        assert self.exec_p.stdin is not None and self.exec_p.stdout is not None
        self._id += 1
        args: dict[str, Any] = {"ir": mod, "typed_args": typed_args, "fuel": 200_000}
        if memory_hex is not None:
            args["memory_hex"] = memory_hex
        if read_memory_len is not None:
            args["read_memory_len"] = read_memory_len
        if expect_memory_hex is not None:
            args["expect_memory_hex"] = expect_memory_hex
        req = {
            "jsonrpc": "2.0",
            "id": self._id,
            "method": "tools/call",
            "params": {"name": "manifold_run", "arguments": args},
        }
        self.exec_p.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
        self.exec_p.stdin.flush()
        line = self.exec_p.stdout.readline()
        if not line:
            return {"ok": False}
        res = json.loads(line).get("result") or {}
        sc = res.get("structuredContent")
        if isinstance(sc, dict):
            return sc
        for item in res.get("content") or []:
            if isinstance(item, dict) and item.get("type") == "text":
                try:
                    return json.loads(item["text"])
                except Exception:
                    pass
        return {"ok": False}

    def eval_hidden_cases(
        self, mod: dict[str, Any] | None, hidden_cases: list[dict[str, Any]]
    ) -> tuple[int, int]:
        if not hidden_cases:
            return 0, 0
        if not isinstance(mod, dict):
            return 0, len(hidden_cases)
        passed = 0
        for c in hidden_cases:
            raw_args = c.get("args", [])
            t_args = [
                a if isinstance(a, dict) and "type" in a else {"type": "i32", "value": int(a)}
                for a in raw_args
            ]
            out = self.run_wasm(
                mod,
                t_args,
                memory_hex=c.get("memory_hex"),
                read_memory_len=c.get("read_memory_len"),
                expect_memory_hex=c.get("expect_memory_hex"),
            )
            if not out.get("ok") or out.get("trapped"):
                continue
            if c.get("expect_memory_hex") is not None:
                if str(out.get("memory_hex") or "").lower() == str(c["expect_memory_hex"]).lower():
                    passed += 1
                continue
            gv = (out.get("result_scalar") or {}).get("value")
            if gv is not None and gv == c.get("expect"):
                passed += 1
        return passed, len(hidden_cases)


class _NativeHeadEval:
    def __init__(self, base_model: Any, ckpt_path: Path, device: torch.device) -> None:
        self.device = device
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            tensors = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        self.layer_split = int(meta["layer_split"])
        self.n_think = int(meta.get("num_think_tokens", 0))
        self.lora_rank = int(meta["lora_rank"])
        self.lora_alpha = float(meta["lora_alpha"])
        self.d_model = int(base_model.config.hidden_size)
        self.n_layers = int(base_model.config.num_hidden_layers)
        self.n_heads = int(base_model.config.num_attention_heads)
        self.n_kv_heads = int(base_model.config.num_key_value_heads)
        self.head_dim = int(getattr(base_model.config, "head_dim", self.d_model // self.n_heads))
        self.wasm_emb = tensors["wasm_emb.weight"].to(device=device, dtype=torch.bfloat16)
        self.sig_emb = tensors["sig_emb.weight"].to(device=device, dtype=torch.bfloat16)
        self.wasm_head_w = tensors["wasm_head.weight"].to(device=device, dtype=torch.float32)
        self.wasm_head_b = tensors["wasm_head.bias"].to(device=device, dtype=torch.float32)
        self.emb_scale = tensors["emb_scale"].to(device=device, dtype=torch.bfloat16).reshape(1)
        self.think_emb = (
            tensors["think_emb.weight"].to(device=device, dtype=torch.bfloat16)
            if self.n_think > 0
            else None
        )
        self.loras: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        scale = self.lora_alpha / self.lora_rank
        for k, v in tensors.items():
            if k.startswith("layers.") and k.endswith(".lora_a"):
                parts = k.split(".")
                li, proj = int(parts[1]), parts[3]
                la = v.T.contiguous().to(device=device, dtype=torch.bfloat16)
                lb = (
                    tensors[k[:-1] + "b"].T.contiguous().to(device=device, dtype=torch.bfloat16)
                ) * scale
                self.loras[(li, proj)] = (la, lb)
        self.inner = base_model.model

    @torch.no_grad()
    def decode_greedy(
        self, h_split: torch.Tensor, iface: InferredInterface, pool: _ManifoldPool
    ) -> tuple[list[int], dict[str, Any] | None]:
        se = self.sig_emb[iface.sig_id : iface.sig_id + 1].unsqueeze(0) * self.emb_scale
        bos = self.wasm_emb[TYPED_BOS_ID : TYPED_BOS_ID + 1].unsqueeze(0) * self.emb_scale
        parts = [h_split.to(torch.bfloat16), se]
        if self.think_emb is not None:
            parts.append(self.think_emb.unsqueeze(0) * self.emb_scale)
        parts.append(bos)
        x = torch.cat(parts, dim=1)
        kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for li in range(self.layer_split, self.n_layers):
            x, kv = _run_layer_kv(
                self.inner,
                li,
                x,
                offset=0,
                past_kv=None,
                n_heads=self.n_heads,
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                loras_dict=self.loras,
            )
            kvs.append(kv)
        logits = (
            (self.inner.norm(x[:, -1, :]).float() @ self.wasm_head_w.T + self.wasm_head_b)[0]
            .cpu()
            .numpy()
        )
        tok_ids: list[int] = []
        tok_names: list[str] = []
        offset = int(x.shape[1])
        for _ in range(MAX_SEQ_LEN):
            valid_ids, _ = pool.query_mask(iface, tok_names, decode=False)
            if not valid_ids:
                break
            best_id = max(valid_ids, key=lambda vid: float(logits[vid]))
            tok_ids.append(best_id)
            tname = TYPED_VOCAB_NAMES[best_id]
            tok_names.append(tname)
            if tname == "return":
                break
            step_x = self.wasm_emb[best_id : best_id + 1].unsqueeze(0) * self.emb_scale
            new_kvs = []
            for idx, li in enumerate(range(self.layer_split, self.n_layers)):
                step_x, kv = _run_layer_kv(
                    self.inner,
                    li,
                    step_x,
                    offset=offset,
                    past_kv=kvs[idx],
                    n_heads=self.n_heads,
                    n_kv_heads=self.n_kv_heads,
                    head_dim=self.head_dim,
                    loras_dict=self.loras,
                )
                new_kvs.append(kv)
            kvs = new_kvs
            offset += 1
            logits = (
                (self.inner.norm(step_x[:, 0, :]).float() @ self.wasm_head_w.T + self.wasm_head_b)[
                    0
                ]
                .cpu()
                .numpy()
            )
        _, mod = pool.query_mask(iface, tok_names, decode=True)
        return tok_ids, mod


class _VocabProjector(nn.Module):
    def __init__(self, ckpt_path: Path, device: torch.device) -> None:
        super().__init__()
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            t = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        if meta.get("arch") != "vc_vocab_result_projector_v1":
            raise ValueError(f"Unexpected projector arch: {meta.get('arch')}")
        self.register_buffer("w_down", t["w_down"].to(device=device, dtype=torch.float32))
        self.register_buffer("b_down", t["b_down"].to(device=device, dtype=torch.float32))
        self.register_buffer("w_up", t["w_up"].to(device=device, dtype=torch.float32))
        self.register_buffer("b_up", t["b_up"].to(device=device, dtype=torch.float32))
        self.register_buffer("out_scale", t["out_scale"].to(device=device, dtype=torch.float32))

    @torch.no_grad()
    def forward(self, h_proto: torch.Tensor) -> torch.Tensor:
        hf = h_proto.float()
        hid = F.gelu(F.linear(hf, self.w_down, self.b_down), approximate="tanh")
        delta = F.linear(hid, self.w_up, self.b_up)
        return (hf + delta) * self.out_scale.unsqueeze(0)


@torch.no_grad()
def _extract_h_split(
    model: Any, tokenizer: Any, text: str, layer_split: int, device: torch.device, max_len: int = 96
) -> torch.Tensor:
    inner = model.model
    ids = tokenizer.encode(text, add_special_tokens=False)[:max_len]
    inp = torch.tensor([ids], device=device)
    x = inner.embed_tokens(inp)
    n_heads = int(model.config.num_attention_heads)
    n_kv_heads = int(model.config.num_key_value_heads)
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // n_heads))
    for li in range(layer_split):
        x, _ = _run_layer_kv(
            inner,
            li,
            x,
            offset=0,
            past_kv=None,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
        )
    return x


@torch.no_grad()
def _stream_interleaved_readout_pt(
    model: Any,
    tokenizer: Any,
    readout_prompt: str,
    injected_tokens: torch.Tensor | None,
    *,
    layer_split: int,
    device: torch.device,
    max_new_tokens: int = 24,
) -> tuple[str, torch.Tensor]:
    """Dual-KV-cached readout matching `mlx_runtime.py` bit-for-bit.

    Returns (decoded_text, first_token_logits_f32).
    """
    inner = model.model
    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    n_kv_heads = int(model.config.num_key_value_heads)
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // n_heads))
    ids = tokenizer.encode(readout_prompt, add_special_tokens=False)[:160]
    x_lo = inner.embed_tokens(torch.tensor([ids], device=device))

    kv_lo: list[tuple[torch.Tensor, torch.Tensor]] = []
    for li in range(layer_split):
        x_lo, kv = _run_layer_kv(
            inner,
            li,
            x_lo,
            offset=0,
            past_kv=None,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
        )
        kv_lo.append(kv)
    lo_offset = len(ids)

    x_up = x_lo
    if injected_tokens is not None:
        inj = injected_tokens.to(device=device, dtype=x_lo.dtype).unsqueeze(0)
        x_up = torch.cat([x_lo, inj], dim=1)
    kv_up: list[tuple[torch.Tensor, torch.Tensor]] = []
    for li in range(layer_split, n_layers):
        x_up, kv = _run_layer_kv(
            inner,
            li,
            x_up,
            offset=0,
            past_kv=None,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
        )
        kv_up.append(kv)
    up_offset = int(x_up.shape[1])

    first_logits = model.lm_head(inner.norm(x_up[:, -1:, :]))[0, 0].float()
    cur_tok = int(first_logits.argmax().item())
    stop_set = set(STOP_SET)
    if tokenizer.eos_token_id is not None:
        stop_set.add(int(tokenizer.eos_token_id))
    gen: list[int] = []
    for step in range(max_new_tokens):
        if cur_tok < 0 or cur_tok in stop_set:
            break
        gen.append(cur_tok)
        if step + 1 >= max_new_tokens:
            break
        sx = inner.embed_tokens(torch.tensor([[cur_tok]], device=device))
        new_kv_lo = []
        for li in range(layer_split):
            sx, kv = _run_layer_kv(
                inner,
                li,
                sx,
                offset=lo_offset,
                past_kv=kv_lo[li],
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
            )
            new_kv_lo.append(kv)
        kv_lo = new_kv_lo
        lo_offset += 1
        new_kv_up = []
        for idx, li in enumerate(range(layer_split, n_layers)):
            sx, kv = _run_layer_kv(
                inner,
                li,
                sx,
                offset=up_offset,
                past_kv=kv_up[idx],
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
            )
            new_kv_up.append(kv)
        kv_up = new_kv_up
        up_offset += 1
        cur_tok = int(model.lm_head(inner.norm(sx[:, 0:1, :]))[0, 0].argmax().item())
    return tokenizer.decode(gen, skip_special_tokens=True).strip(), first_logits


def _pool_features_zero_q(hs_np: np.ndarray) -> np.ndarray:
    hs = hs_np.astype(np.float32)
    pooled = np.mean(hs, axis=0)
    feat = np.concatenate([pooled, hs[-1]], axis=0)
    rms = float(np.sqrt(np.mean(feat * feat) + 1e-6))
    return (feat / rms).astype(np.float32)


def _load_4b_gate(
    ckpt_path: Path, device: torch.device, hf_repo: str, hf_path: str
) -> dict[str, Any]:
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        tensors = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
    size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 3)
    print(f"Loaded pre-trained gate {ckpt_path} ({size_mb} MB, meta={meta})", flush=True)
    return {
        "norm_w": tensors["norm_w"].to(device=device, dtype=torch.float32),
        "w1": tensors["w1"].to(device=device, dtype=torch.float32),
        "b1": tensors["b1"].to(device=device, dtype=torch.float32),
        "w_bin": tensors["w_bin"].to(device=device, dtype=torch.float32),
        "b_bin": tensors["b_bin"].to(device=device, dtype=torch.float32),
        "w_mode": tensors["w_mode"].to(device=device, dtype=torch.float32),
        "b_mode": tensors["b_mode"].to(device=device, dtype=torch.float32),
        "train_rows": 188,
        "d_model": int(meta.get("d_model", "2560")),
        "hidden_dim": int(meta.get("hidden_dim", "256")),
        "size_mb": size_mb,
        "train_seconds": 0.0,
        "final_loss": None,
        "hf_path": f"{hf_repo}/{hf_path}",
    }


def _train_and_upload_4b_gate(
    model: Any,
    tokenizer: Any,
    *,
    layer_split: int,
    eval_prompt_sets: dict[str, set[str]],
    device: torch.device,
    out_ckpt: Path,
    hf_repo: str,
    hf_path: str,
) -> dict[str, Any]:
    rows: list[tuple[str, int, int]] = []
    for p in [*TRAIN_CHAT_PROSE, *EXTRA_ADVERSARIAL_NON_COMPUTE]:
        rows.append((p, 0, 0))
    for p in TRAIN_TOOL_OR_REPO:
        rows.append((p, 0, 1))
    for p in [*TRAIN_LATENT_COMPUTE, *EXTRA_STRUCTURED_COMPUTE]:
        rows.append((p, 1, 2))

    # Strict zero-overlap contamination guard against ALL 3 eval splits
    for p, _, _ in rows:
        pl = p.strip().lower()
        for sname, pset in eval_prompt_sets.items():
            if pl in pset:
                raise RuntimeError(f"Gate training prompt leaks into {sname}: {p!r}")

    t0 = time.perf_counter()
    feats, yb, ym = [], [], []
    for p, bl, ml in rows:
        h_s = _extract_h_split(model, tokenizer, p, layer_split, device, max_len=96)[0]
        feats.append(_pool_features_zero_q(h_s.float().cpu().numpy()))
        yb.append(bl)
        ym.append(ml)
    feats_arr = np.stack(feats, axis=0)
    d_model = feats_arr.shape[1] // 2
    hidden_dim = 256
    rng = np.random.default_rng(37)
    s1 = 1.0 / math.sqrt(float(2 * d_model))
    s2 = 1.0 / math.sqrt(float(hidden_dim))

    norm_w = nn.Parameter(torch.ones((2 * d_model,), device=device, dtype=torch.float32))
    w1 = nn.Parameter(
        torch.tensor(
            rng.normal(0.0, s1, (hidden_dim, 2 * d_model)).astype(np.float32), device=device
        )
    )
    b1 = nn.Parameter(torch.zeros((hidden_dim,), device=device, dtype=torch.float32))
    w_bin = nn.Parameter(
        torch.tensor(rng.normal(0.0, s2, (1, hidden_dim)).astype(np.float32), device=device)
    )
    b_bin = nn.Parameter(torch.zeros((1,), device=device, dtype=torch.float32))
    w_mode = nn.Parameter(
        torch.tensor(rng.normal(0.0, s2, (3, hidden_dim)).astype(np.float32), device=device)
    )
    b_mode = nn.Parameter(torch.zeros((3,), device=device, dtype=torch.float32))

    x_all = torch.tensor(feats_arr, device=device, dtype=torch.float32)
    yb_t = torch.tensor(yb, device=device, dtype=torch.float32)
    ym_t = torch.tensor(ym, device=device, dtype=torch.long)

    opt = torch.optim.AdamW(
        [norm_w, w1, b1, w_bin, b_bin, w_mode, b_mode], lr=3e-3, weight_decay=1e-2
    )
    n = len(rows)
    final_loss = 0.0
    for ep in range(1, 61):
        perm = rng.permutation(n)
        for s in range(0, n, 32):
            idx = torch.tensor(perm[s : s + 32], device=device, dtype=torch.long)
            xn = x_all[idx] * norm_w.unsqueeze(0)
            h = F.gelu(F.linear(xn, w1, b1), approximate="tanh")
            lb = F.linear(h, w_bin, b_bin).squeeze(-1)
            lm = F.linear(h, w_mode, b_mode)
            bce = F.binary_cross_entropy_with_logits(lb, yb_t[idx])
            ce = F.cross_entropy(lm, ym_t[idx])
            reg = 1e-3 * (w1.pow(2).sum() + w_bin.pow(2).sum() + w_mode.pow(2).sum())
            loss = bce + ce + reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if ep in (1, 30, 60):
            with torch.no_grad():
                xn = x_all * norm_w.unsqueeze(0)
                h = F.gelu(F.linear(xn, w1, b1), approximate="tanh")
                lb = F.linear(h, w_bin, b_bin).squeeze(-1)
                lm = F.linear(h, w_mode, b_mode)
                final_loss = float(
                    (
                        F.binary_cross_entropy_with_logits(lb, yb_t)
                        + F.cross_entropy(lm, ym_t)
                        + 1e-3 * (w1.pow(2).sum() + w_bin.pow(2).sum() + w_mode.pow(2).sum())
                    ).item()
                )
            print(f"  [4B v37 gate] ep={ep:02d}/60 loss={final_loss:.4f}", flush=True)

    tensors = {
        "pool_q": torch.zeros((d_model,), dtype=torch.float32),
        "norm_w": norm_w.detach().cpu().contiguous(),
        "w1": w1.detach().cpu().contiguous(),
        "b1": b1.detach().cpu().contiguous(),
        "w_bin": w_bin.detach().cpu().contiguous(),
        "b_bin": b_bin.detach().cpu().contiguous(),
        "w_mode": w_mode.detach().cpu().contiguous(),
        "b_mode": b_mode.detach().cpu().contiguous(),
    }
    meta = {
        "arch": "vc_single_pass_gate_v1",
        "d_model": str(d_model),
        "hidden_dim": str(hidden_dim),
        "threshold": "0.500000",
        "layer_split": str(layer_split),
        "source_model": "Qwen/Qwen3-4B",
    }
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_ckpt), metadata=meta)
    size_mb = round(out_ckpt.stat().st_size / (1024 * 1024), 3)
    train_s = round(time.perf_counter() - t0, 2)
    print(f"Saved {out_ckpt} ({size_mb} MB) in {train_s}s", flush=True)

    token = os.environ.get("HF_TOKEN")
    if token and hf_repo:
        HfApi(token=token).upload_file(
            path_or_fileobj=str(out_ckpt),
            path_in_repo=hf_path,
            repo_id=hf_repo,
            repo_type="model",
            commit_message="Upload compact Qwen3-4B v37 SinglePassLatentGate (188 disjoint prompts)",
        )
        print(f"Uploaded {hf_repo}/{hf_path}", flush=True)

    return {
        "norm_w": tensors["norm_w"].to(device),
        "w1": tensors["w1"].to(device),
        "b1": tensors["b1"].to(device),
        "w_bin": tensors["w_bin"].to(device),
        "b_bin": tensors["b_bin"].to(device),
        "w_mode": tensors["w_mode"].to(device),
        "b_mode": tensors["b_mode"].to(device),
        "train_rows": len(rows),
        "d_model": d_model,
        "hidden_dim": hidden_dim,
        "size_mb": size_mb,
        "train_seconds": train_s,
        "final_loss": round(final_loss, 5),
        "hf_path": f"{hf_repo}/{hf_path}",
    }


@torch.no_grad()
def _gate_predict(gate: dict[str, Any], h_split: torch.Tensor) -> tuple[bool, float, str]:
    feat = torch.tensor(
        _pool_features_zero_q(h_split[0].float().cpu().numpy()),
        device=h_split.device,
        dtype=torch.float32,
    )
    xn = feat * gate["norm_w"]
    h = F.gelu(F.linear(xn, gate["w1"], gate["b1"]), approximate="tanh")
    p_exec = float(torch.sigmoid(F.linear(h, gate["w_bin"], gate["b_bin"])[0]).item())
    mode_idx = int(F.linear(h, gate["w_mode"], gate["b_mode"]).argmax().item())
    return (p_exec >= 0.5), p_exec, GATE_MODES[mode_idx]


def _upload_report(report: dict[str, Any], repo: str, path_in_repo: str) -> None:
    out_path = Path("/tmp/p2_4b_single_stack_results.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    token = os.environ.get("HF_TOKEN")
    if token and repo:
        try:
            HfApi(token=token).upload_file(
                path_or_fileobj=str(out_path),
                path_in_repo=path_in_repo,
                repo_id=repo,
                repo_type="dataset",
                commit_message="Update unified Qwen3-4B single-stack M1/M2 results",
            )
            print(f"[hf-upload] {repo}/{path_in_repo}", flush=True)
        except Exception as exc:
            print(f"[hf-upload-warn] {exc}", flush=True)


def _eval_dataset(
    name: str,
    prompts: list[dict[str, Any]],
    targets: dict[str, dict[str, Any]],
    *,
    model: Any,
    tokenizer: Any,
    gate: dict[str, Any],
    native_head: _NativeHeadEval,
    proj: _VocabProjector,
    pool: _ManifoldPool,
    layer_split: int,
    device: torch.device,
) -> dict[str, Any]:
    print(
        f"Evaluating unified Qwen3-4B single-stack on {name} ({len(prompts)} reqs)...", flush=True
    )
    # 2 warmups excluded from stats
    for w_req in prompts[:2]:
        _stream_interleaved_readout_pt(
            model,
            tokenizer,
            f"{w_req['prompt']}\nResult:",
            None,
            layer_split=layer_split,
            device=device,
            max_new_tokens=8,
        )

    outcomes: Counter[str] = Counter()
    auto_ans_pairs: list[tuple[str, float]] = []
    auto_strict_pairs: list[tuple[str, float]] = []
    base_ans_pairs: list[tuple[str, float]] = []
    auto_ans_flags: list[bool] = []
    base_ans_flags: list[bool] = []
    auto_lat_compute: list[float] = []
    base_lat_compute: list[float] = []
    by_stratum: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "auto_strict": 0,
            "auto_ans": 0,
            "auto_raw_exact": 0,
            "auto_trap": 0,
            "base_ans": 0,
        }
    )
    comp_total = 0
    comp_routed = 0
    noncomp_total = 0
    noncomp_bypass = 0
    bypass_exact_text = 0
    bypass_max_logit_diff = 0.0

    for idx, req in enumerate(prompts, start=1):
        rid = str(req["request_id"])
        raw_p = str(req["prompt"])
        ro_p = f"{raw_p}\nResult:"
        tgt = targets[rid]
        is_comp = bool(tgt.get("is_compute", True))
        fam = str(tgt.get("family") or "default")
        stratum = str(tgt.get("stratum") or fam)
        exp_ans = str(tgt.get("expected_answer") or "")
        st = by_stratum[stratum]
        st["total"] += 1

        # 1. base_llm_only
        _sync()
        tb0 = time.perf_counter()
        base_txt, base_l0 = _stream_interleaved_readout_pt(
            model, tokenizer, ro_p, None, layer_split=layer_split, device=device, max_new_tokens=20
        )
        _sync()
        base_ms = (time.perf_counter() - tb0) * 1000.0

        # 2. autonomous_full
        _sync()
        ta0 = time.perf_counter()
        h_s = _extract_h_split(model, tokenizer, raw_p, layer_split, device, max_len=96)
        should_exec, _prob, _mode = _gate_predict(gate, h_s)

        if not should_exec:
            auto_txt, auto_l0 = _stream_interleaved_readout_pt(
                model,
                tokenizer,
                ro_p,
                None,
                layer_split=layer_split,
                device=device,
                max_new_tokens=20,
            )
            _sync()
            auto_ms = (time.perf_counter() - ta0) * 1000.0
            ldiff = float((auto_l0 - base_l0).abs().max().item())
            bypass_max_logit_diff = max(bypass_max_logit_diff, ldiff)
            if not is_comp:
                noncomp_total += 1
                noncomp_bypass += 1
                if auto_txt == base_txt:
                    bypass_exact_text += 1
                outcomes["bypass_ok"] += 1
            else:
                comp_total += 1
                outcomes["route_missed"] += 1
                b_ok = _semantic_match(base_txt, exp_ans)
                a_ok = _semantic_match(auto_txt, exp_ans)
                auto_ans_pairs.append((fam, 0.0))
                auto_strict_pairs.append((fam, 0.0))
                base_ans_pairs.append((fam, 1.0 if b_ok else 0.0))
                auto_ans_flags.append(a_ok)
                base_ans_flags.append(b_ok)
                auto_lat_compute.append(auto_ms)
                base_lat_compute.append(base_ms)
                st["base_ans"] += int(b_ok)
            continue

        if not is_comp:
            noncomp_total += 1
            outcomes["false_trigger"] += 1
            continue

        comp_total += 1
        comp_routed += 1
        iface = infer_interface_from_prompt(raw_p)
        cond_p = _format_sig_header_v1(
            iface.spec_prompt,
            param_types=iface.param_types,
            result_type=iface.result_type,
            locs=iface.locs,
            has_memory=iface.has_memory,
        )
        h_cond = _extract_h_split(model, tokenizer, cond_p, layer_split, device, max_len=96)
        _tids, mod = native_head.decode_greedy(h_cond, iface, pool)
        raw_out: str | None = None
        auto_txt = ""
        trapped = False
        invalid_ir = mod is None
        if mod is not None:
            run_res = pool.run_wasm(mod, iface.typed_args, memory_hex=iface.memory_hex)
            if not run_res.get("ok") or run_res.get("trapped"):
                trapped = True
            else:
                gv = (run_res.get("result_scalar") or {}).get("value")
                raw_out = format_live_wasm_result(
                    int(gv if gv is not None else 0), iface.output_format
                )
                h_pr = _extract_h_split(
                    model, tokenizer, f" ⟦{raw_out}⟧", layer_split, device, max_len=64
                )[0]
                inj = proj(h_pr)
                auto_txt, _ = _stream_interleaved_readout_pt(
                    model,
                    tokenizer,
                    ro_p,
                    inj,
                    layer_split=layer_split,
                    device=device,
                    max_new_tokens=24,
                )
        _sync()
        auto_ms = (time.perf_counter() - ta0) * 1000.0
        auto_lat_compute.append(auto_ms)
        base_lat_compute.append(base_ms)

        b_ok = _semantic_match(base_txt, exp_ans)
        a_ans_ok = (not trapped) and (not invalid_ir) and _semantic_match(auto_txt, exp_ans)
        raw_exact = (raw_out is not None) and _semantic_match(raw_out, exp_ans)
        hid_p, hid_n = pool.eval_hidden_cases(mod, list(tgt.get("hidden_cases") or []))
        hid_ok = (hid_p == hid_n) if hid_n > 0 else False
        strict_ok = a_ans_ok and hid_ok

        auto_ans_pairs.append((fam, 1.0 if a_ans_ok else 0.0))
        auto_strict_pairs.append((fam, 1.0 if strict_ok else 0.0))
        base_ans_pairs.append((fam, 1.0 if b_ok else 0.0))
        auto_ans_flags.append(a_ans_ok)
        base_ans_flags.append(b_ok)
        st["auto_strict"] += int(strict_ok)
        st["auto_ans"] += int(a_ans_ok)
        st["auto_raw_exact"] += int(raw_exact)
        st["auto_trap"] += int(trapped)
        st["base_ans"] += int(b_ok)
        if invalid_ir:
            outcomes["invalid_ir"] += 1
        elif trapped:
            outcomes["trap"] += 1
        elif strict_ok:
            outcomes["solved"] += 1
        else:
            outcomes["wrong_answer"] += 1

        if idx % 100 == 0 or idx == len(prompts):
            print(
                f"  [{name}] {idx}/{len(prompts)} routed={comp_routed}/{comp_total} "
                f"bypass={noncomp_bypass}/{noncomp_total} strict={int(sum(x for _, x in auto_strict_pairs))} "
                f"ans={int(sum(x for _, x in auto_ans_pairs))} base={int(sum(x for _, x in base_ans_pairs))}",
                flush=True,
            )

    res = {
        "total_requests": len(prompts),
        "compute_requests": comp_total,
        "non_compute_controls": noncomp_total,
        "routing_compute_triggered": f"{comp_routed}/{comp_total}",
        "routing_non_compute_bypass_ok": f"{noncomp_bypass}/{noncomp_total}",
        "bypass_exact_text_parity_vs_base": f"{bypass_exact_text}/{noncomp_total}",
        "bypass_first_token_max_logit_diff": round(bypass_max_logit_diff, 6),
        "autonomous_summary": {
            "answer_accuracy_no_rescue_ci": _family_bootstrap_ci(auto_ans_pairs),
            "strict_autonomous_ci": _family_bootstrap_ci(auto_strict_pairs),
            "terminal_outcomes": dict(outcomes),
        },
        "base_llm_summary": {
            "answer_accuracy_no_rescue_ci": _family_bootstrap_ci(base_ans_pairs),
        },
        "latency_ms_compute": {
            "autonomous_p50": _percentile(auto_lat_compute, 0.50),
            "autonomous_p95": _percentile(auto_lat_compute, 0.95),
            "base_p50": _percentile(base_lat_compute, 0.50),
            "base_p95": _percentile(base_lat_compute, 0.95),
            "paired_ratio_base_over_autonomous": _paired_latency_ratio_ci(
                base_lat_compute, auto_lat_compute
            ),
        },
        "paired_answer_accuracy_vs_base": _mcnemar_exact(auto_ans_flags, base_ans_flags),
        "by_stratum": dict(by_stratum),
    }
    print(
        f"  DONE [{name}]: strict={int(sum(x for _, x in auto_strict_pairs))}/{comp_total} "
        f"ans={int(sum(x for _, x in auto_ans_pairs))}/{comp_total} "
        f"base={int(sum(x for _, x in base_ans_pairs))}/{comp_total} "
        f"bypass={noncomp_bypass}/{noncomp_total} p50={res['latency_ms_compute']['autonomous_p50']}ms",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="Qwen/Qwen3-4B")
    parser.add_argument("--data-dir", type=Path, default=Path("/vcdata"))
    parser.add_argument("--models-dir", type=Path, default=Path("/vcmodels"))
    parser.add_argument("--layer-split", type=int, default=28)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--skip-gate-train",
        action="store_true",
        help="Load pre-uploaded qwen3_4b_v37_single_pass_gate.safetensors from --models-dir",
    )
    parser.add_argument("--hf-push-model-repo", default="swolf616/vectorcompiler")
    parser.add_argument("--hf-push-gate-path", default="qwen3_4b_v37_single_pass_gate.safetensors")
    parser.add_argument("--hf-push-data-repo", default="swolf616/vectorcompiler-data-v13")
    parser.add_argument(
        "--hf-push-results-path",
        default="research_v1/m1_m2_single_stack_qwen3_4b_results.json",
    )
    args = parser.parse_args()

    t_job0 = time.perf_counter()
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    manifold_bin = Path("/tmp/manifold")
    shutil.copy2(args.data_dir / "bin" / "manifold-linux-x86_64", manifold_bin)
    manifold_bin.chmod(0o755)
    pool = _ManifoldPool(manifold_bin)

    def _load_split(rel: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        d = args.data_dir / "research_v1" / rel
        ps = [
            json.loads(line)
            for line in (d / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ts = {
            str(json.loads(line)["request_id"]): json.loads(line)
            for line in (d / "targets.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        return ps, ts

    splits = {
        "pilot_120": _load_split("pilot_120"),
        "sealed_600_cohort_1": _load_split("sealed_600_cohort_1"),
        "sealed_600_cohort_2": _load_split("sealed_600_cohort_2"),
    }
    eval_prompt_sets = {
        name: {str(r["prompt"]).strip().lower() for r in ps} for name, (ps, _) in splits.items()
    }

    print(
        f"Loading frozen {args.backbone} (bf16, sdpa) on {torch.cuda.get_device_name(0)}...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    model = AutoModelForCausalLM.from_pretrained(
        args.backbone, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    gate_ckpt = Path("/tmp/qwen3_4b_v37_single_pass_gate.safetensors")
    if args.skip_gate_train:
        gate = _load_4b_gate(
            args.models_dir / args.hf_push_gate_path,
            device,
            args.hf_push_model_repo,
            args.hf_push_gate_path,
        )
    else:
        gate = _train_and_upload_4b_gate(
            model,
            tokenizer,
            layer_split=args.layer_split,
            eval_prompt_sets=eval_prompt_sets,
            device=device,
            out_ckpt=gate_ckpt,
            hf_repo=args.hf_push_model_repo,
            hf_path=args.hf_push_gate_path,
        )

    native_head = _NativeHeadEval(model, args.models_dir / "qwen3_4b_exec_rloo.safetensors", device)
    proj = _VocabProjector(
        args.models_dir / "qwen3_4b_v33_vocab_result_projector.safetensors", device
    )

    report: dict[str, Any] = {
        "protocol_version": "research_v1",
        "milestone": "P2_unified_qwen3_4b_single_stack_m1_m2",
        "backbone": args.backbone,
        "precision": "bf16",
        "gpu": torch.cuda.get_device_name(0),
        "layer_split": args.layer_split,
        "seed": args.seed,
        "assets": {
            "gate": f"{args.hf_push_model_repo}/{args.hf_push_gate_path}",
            "head": f"{args.hf_push_model_repo}/qwen3_4b_exec_rloo.safetensors",
            "projector": f"{args.hf_push_model_repo}/qwen3_4b_v33_vocab_result_projector.safetensors",
        },
        "gate_training": {
            k: gate[k]
            for k in (
                "train_rows",
                "d_model",
                "hidden_dim",
                "size_mb",
                "train_seconds",
                "final_loss",
                "hf_path",
            )
        },
        "evaluations": {},
        "wall_seconds": 0.0,
    }

    for sname in ("pilot_120", "sealed_600_cohort_1", "sealed_600_cohort_2"):
        ps, ts = splits[sname]
        report["evaluations"][sname] = _eval_dataset(
            sname,
            ps,
            ts,
            model=model,
            tokenizer=tokenizer,
            gate=gate,
            native_head=native_head,
            proj=proj,
            pool=pool,
            layer_split=args.layer_split,
            device=device,
        )
        report["wall_seconds"] = round(time.perf_counter() - t_job0, 2)
        _upload_report(report, args.hf_push_data_repo, args.hf_push_results_path)

    pool.close()
    print(f"Completed P2 unified Qwen3-4B single-stack in {report['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
