"""Canonical prompt-only interface extraction & optional `H_split` neural extractor head.

Provides:
- `InferredInterface`: structured signature, memory buffer, typed arguments, and output format.
- `canonical_sig_id`: matches the canonical Macro-IR v4 training convention (`0=scalar i32`,
  `1=i64`, `2=f32`, `3=memory`, `4=iterative i32 loop`).
- `NeuralInterfaceExtractor`: lightweight (`~2 MB` F16 at `d_model=5120, hidden_dim=96`)
  multi-task attention-pool + MLP head over frozen `H_split` predicting
  `(has_memory, n_locals_bucket, result_type, sig_id, output_format)`.
- `infer_interface_from_prompt`: task-agnostic syntactic parser supporting hex/binary literals,
  single/dual `i32`/`u8`/`i64` inline arrays, slice+scalar prompts, distinct duplicate operands,
  expanded iterative cues, and optional `NeuralInterfaceExtractor` refinement.
"""

from __future__ import annotations

import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .latent_gate import (
    _gelu_tanh,
    _load_safetensors_np,
    _save_safetensors_np,
    _sigmoid,
    _softmax,
    _validate_h_split,
)

INTERFACE_EXTRACTOR_ARCH = "vc_interface_extractor_v1"
LOCALS_BUCKETS: tuple[int, ...] = (0, 2, 4)
RESULT_TYPES: tuple[str, ...] = ("i32", "i64", "f32")
OUTPUT_FORMATS: tuple[str, ...] = ("int", "hex", "bool", "json_even")


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _i64(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    return x - 0x10000000000000000 if x >= 0x8000000000000000 else x


def canonical_sig_id(
    param_types: list[str],
    result_type: str,
    locs: list[str] | None = None,
    has_memory: bool = False,
) -> int:
    """Return the canonical Macro-IR `sig_id` matching SFT/RL training & `eval_bundle_296`."""
    if has_memory:
        return 3
    if result_type == "i64" or "i64" in param_types:
        return 1
    if result_type == "f32" or "f32" in param_types:
        return 2
    if locs:
        return 4
    return 0


@dataclass(frozen=True)
class InferredInterface:
    """Prompt-inferred Wasm interface. An unresolved argument has a None value."""

    spec_prompt: str
    param_types: list[str]
    result_type: str
    locs: list[str]
    has_memory: bool
    sig_id: int
    typed_args: list[dict[str, Any]]
    memory_hex: str | None
    output_format: str  # "int" | "hex" | "bool" | "json_even"


@dataclass(frozen=True, slots=True)
class NeuralInterfacePrediction:
    """Structured prediction returned by `NeuralInterfaceExtractor`."""

    has_memory_prob: float
    n_locals: int
    locals_probs: dict[str, float]
    result_type: str
    result_type_prob: float
    sig_id: int
    sig_probs: list[float]
    output_format: str
    output_format_prob: float

    @property
    def needs_locals_prob(self) -> float:
        return float(self.locals_probs.get("2", 0.0) + self.locals_probs.get("4", 0.0))


class NeuralInterfaceExtractor:
    """Compact multi-task residual classifier (`~1.98 MB` F16 at `d=5120, h=96`)."""

    def __init__(
        self,
        *,
        d_model: int,
        hidden_dim: int = 96,
        pool_q: Any,
        norm_w: Any,
        w1: Any,
        b1: Any,
        w_mem: Any,
        b_mem: Any,
        w_locs: Any,
        b_locs: Any,
        w_rtype: Any,
        b_rtype: Any,
        w_sig: Any,
        b_sig: Any,
        w_fmt: Any,
        b_fmt: Any,
        layer_split: int = 20,
        source_model: str = "",
    ) -> None:
        import numpy as np

        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.layer_split = int(layer_split)
        self.source_model = str(source_model)
        self.pool_q = np.ascontiguousarray(pool_q, dtype=np.float32)
        self.norm_w = np.ascontiguousarray(norm_w, dtype=np.float32)
        self.w1 = np.ascontiguousarray(w1, dtype=np.float32)
        self.b1 = np.ascontiguousarray(b1, dtype=np.float32)
        self.w_mem = np.ascontiguousarray(w_mem, dtype=np.float32)
        self.b_mem = np.ascontiguousarray(b_mem, dtype=np.float32)
        self.w_locs = np.ascontiguousarray(w_locs, dtype=np.float32)
        self.b_locs = np.ascontiguousarray(b_locs, dtype=np.float32)
        self.w_rtype = np.ascontiguousarray(w_rtype, dtype=np.float32)
        self.b_rtype = np.ascontiguousarray(b_rtype, dtype=np.float32)
        self.w_sig = np.ascontiguousarray(w_sig, dtype=np.float32)
        self.b_sig = np.ascontiguousarray(b_sig, dtype=np.float32)
        self.w_fmt = np.ascontiguousarray(w_fmt, dtype=np.float32)
        self.b_fmt = np.ascontiguousarray(b_fmt, dtype=np.float32)

        expected = (
            ("pool_q", self.pool_q.shape, (self.d_model,)),
            ("norm_w", self.norm_w.shape, (2 * self.d_model,)),
            ("w1", self.w1.shape, (self.hidden_dim, 2 * self.d_model)),
            ("b1", self.b1.shape, (self.hidden_dim,)),
            ("w_mem", self.w_mem.shape, (1, self.hidden_dim)),
            ("b_mem", self.b_mem.shape, (1,)),
            ("w_locs", self.w_locs.shape, (3, self.hidden_dim)),
            ("b_locs", self.b_locs.shape, (3,)),
            ("w_rtype", self.w_rtype.shape, (3, self.hidden_dim)),
            ("b_rtype", self.b_rtype.shape, (3,)),
            ("w_sig", self.w_sig.shape, (5, self.hidden_dim)),
            ("b_sig", self.b_sig.shape, (5,)),
            ("w_fmt", self.w_fmt.shape, (4, self.hidden_dim)),
            ("b_fmt", self.b_fmt.shape, (4,)),
        )
        for name, got, want in expected:
            if got != want:
                raise ValueError(f"{name} shape mismatch: got {got}, expected {want}")

    @classmethod
    def random_init(
        cls,
        d_model: int,
        hidden_dim: int = 96,
        *,
        seed: int = 40042,
        layer_split: int = 20,
        source_model: str = "",
    ) -> NeuralInterfaceExtractor:
        import numpy as np

        rng = np.random.default_rng(seed)
        s1 = 1.0 / math.sqrt(float(2 * d_model))
        s2 = 1.0 / math.sqrt(float(hidden_dim))
        return cls(
            d_model=d_model,
            hidden_dim=hidden_dim,
            pool_q=rng.normal(0.0, 0.02, size=(d_model,)).astype(np.float32),
            norm_w=np.ones((2 * d_model,), dtype=np.float32),
            w1=rng.normal(0.0, s1, size=(hidden_dim, 2 * d_model)).astype(np.float32),
            b1=np.zeros((hidden_dim,), dtype=np.float32),
            w_mem=rng.normal(0.0, s2, size=(1, hidden_dim)).astype(np.float32),
            b_mem=np.zeros((1,), dtype=np.float32),
            w_locs=rng.normal(0.0, s2, size=(3, hidden_dim)).astype(np.float32),
            b_locs=np.zeros((3,), dtype=np.float32),
            w_rtype=rng.normal(0.0, s2, size=(3, hidden_dim)).astype(np.float32),
            b_rtype=np.zeros((3,), dtype=np.float32),
            w_sig=rng.normal(0.0, s2, size=(5, hidden_dim)).astype(np.float32),
            b_sig=np.zeros((5,), dtype=np.float32),
            w_fmt=rng.normal(0.0, s2, size=(4, hidden_dim)).astype(np.float32),
            b_fmt=np.zeros((4,), dtype=np.float32),
            layer_split=layer_split,
            source_model=source_model,
        )

    @property
    def param_count(self) -> int:
        return int(
            self.pool_q.size
            + self.norm_w.size
            + self.w1.size
            + self.b1.size
            + self.w_mem.size
            + self.b_mem.size
            + self.w_locs.size
            + self.b_locs.size
            + self.w_rtype.size
            + self.b_rtype.size
            + self.w_sig.size
            + self.b_sig.size
            + self.w_fmt.size
            + self.b_fmt.size
        )

    def extract_features(self, h_split: Any) -> Any:
        import numpy as np

        hs = _validate_h_split(h_split, self.d_model)
        scores = (hs @ self.pool_q) / math.sqrt(float(self.d_model))
        weights = _softmax(scores)
        pooled = weights @ hs
        feat = np.concatenate([pooled, hs[-1]], axis=0)
        rms = float(np.sqrt(np.mean(feat * feat) + 1e-6))
        return np.asarray((feat / rms) * self.norm_w, dtype=np.float32)

    def predict(self, h_split: Any) -> NeuralInterfacePrediction:
        import numpy as np

        feat = self.extract_features(h_split)
        h = _gelu_tanh(self.w1 @ feat + self.b1)
        p_mem = _sigmoid(float((self.w_mem @ h + self.b_mem)[0]))
        locs_p = _softmax(self.w_locs @ h + self.b_locs)
        rtype_p = _softmax(self.w_rtype @ h + self.b_rtype)
        sig_p = _softmax(self.w_sig @ h + self.b_sig)
        fmt_p = _softmax(self.w_fmt @ h + self.b_fmt)
        li = int(np.argmax(locs_p))
        ri = int(np.argmax(rtype_p))
        si = int(np.argmax(sig_p))
        fi = int(np.argmax(fmt_p))
        return NeuralInterfacePrediction(
            has_memory_prob=p_mem,
            n_locals=LOCALS_BUCKETS[li],
            locals_probs={str(LOCALS_BUCKETS[i]): float(locs_p[i]) for i in range(3)},
            result_type=RESULT_TYPES[ri],
            result_type_prob=float(rtype_p[ri]),
            sig_id=si,
            sig_probs=[float(x) for x in sig_p],
            output_format=OUTPUT_FORMATS[fi],
            output_format_prob=float(fmt_p[fi]),
        )

    def save(self, path: str | Path, *, dtype: str = "float16") -> None:
        import numpy as np

        np_dt = np.float16 if dtype == "float16" else np.float32
        tensors = {
            "pool_q": self.pool_q.astype(np_dt),
            "norm_w": self.norm_w.astype(np_dt),
            "w1": self.w1.astype(np_dt),
            "b1": self.b1.astype(np_dt),
            "w_mem": self.w_mem.astype(np_dt),
            "b_mem": self.b_mem.astype(np_dt),
            "w_locs": self.w_locs.astype(np_dt),
            "b_locs": self.b_locs.astype(np_dt),
            "w_rtype": self.w_rtype.astype(np_dt),
            "b_rtype": self.b_rtype.astype(np_dt),
            "w_sig": self.w_sig.astype(np_dt),
            "b_sig": self.b_sig.astype(np_dt),
            "w_fmt": self.w_fmt.astype(np_dt),
            "b_fmt": self.b_fmt.astype(np_dt),
        }
        meta = {
            "arch": INTERFACE_EXTRACTOR_ARCH,
            "d_model": str(self.d_model),
            "hidden_dim": str(self.hidden_dim),
            "layer_split": str(self.layer_split),
            "param_count": str(self.param_count),
            "source_model": self.source_model,
        }
        _save_safetensors_np(path, tensors, meta)

    @classmethod
    def load(cls, path: str | Path) -> NeuralInterfaceExtractor:
        tensors, meta = _load_safetensors_np(path)
        if meta.get("arch") != INTERFACE_EXTRACTOR_ARCH:
            raise ValueError(
                f"unexpected interface extractor arch {meta.get('arch')!r} "
                f"(expected {INTERFACE_EXTRACTOR_ARCH!r})"
            )
        return cls(
            d_model=int(meta["d_model"]),
            hidden_dim=int(meta.get("hidden_dim", "96")),
            layer_split=int(meta.get("layer_split", "20")),
            source_model=str(meta.get("source_model", "")),
            pool_q=tensors["pool_q"],
            norm_w=tensors["norm_w"],
            w1=tensors["w1"],
            b1=tensors["b1"],
            w_mem=tensors["w_mem"],
            b_mem=tensors["b_mem"],
            w_locs=tensors["w_locs"],
            b_locs=tensors["b_locs"],
            w_rtype=tensors["w_rtype"],
            b_rtype=tensors["b_rtype"],
            w_sig=tensors["w_sig"],
            b_sig=tensors["b_sig"],
            w_fmt=tensors["w_fmt"],
            b_fmt=tensors["b_fmt"],
        )


_ITERATIVE_HINT_RE = re.compile(
    r"\b("
    r"loop|iterate|iterations?|iterative|factorial|fibonacci|lucas|tribonacci|pell|padovan|"
    r"catalan|binomial|choose|ncr|gcd|greatest common divisor|lcm|totient|coprime|modpow|"
    r"modular|popcount|set bits|1-bits|bit count|reverse bits|bit reversal|gray|parity|"
    r"collatz|divisor|divisors|prime|primes|triangular|series|harmonic|palindrome|"
    r"double sum|nested|product of|sum of|sum 1|from\s+\d+\s+to|up to|between|"
    r"power|exponent|sqrt|isqrt|square root|digits?|steps?|reach 1|recurrence|"
    r"prefix|running|cumulative|subarray|kadane|inversions?|peaks?|count|until|while|repeat"
    r")\b|\.\.\.|<=.*\bi\b|\bi\s*<=|\bfor\s+\w+\s+in\b|\^\d+\b|\*\*\s*\d",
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
_TYPE_DIM_SUFFIX_RE = re.compile(r"^(?:-bit|x2|x3|-way|-input|-element)\b", re.I)
_POSITIONAL_NOUN_RE = re.compile(
    r"^(?:st|nd|rd|th)\s+(?:byte|element|item|bit|half|part|pass|phase|word|arg|param|input)\b",
    re.I,
)
_BYTE_ARRAY_RE = re.compile(r"\b(?:bytes?|u8|uint8|ascii|chars?|characters?)\b", re.I)
_I64_ARRAY_RE = re.compile(r"\b(?:i64|int64|64-bit\s+(?:array|slice|integers?|elements?))\b", re.I)
_TWO_ARRAY_ELEMENTWISE_RE = re.compile(
    r"\b(?:dot|dot product|inner product|l1|l2|squared|distance|hamming|equal|matching|elementwise|pairwise|zip|diff)\b",
    re.I,
)
_SCALAR_I64_RE = re.compile(r"\b(?:i64|int64|64-bit)\b", re.I)
_INT_SQRT_RE = re.compile(r"\b(?:isqrt|integer square root|floor\s*\(\s*sqrt)\b", re.I)
_INT_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(-?(?:0x[0-9a-fA-F]+|0b[01]+|\d+))(?:(?=(?:st|nd|rd|th)\b)|(?![A-Za-z0-9_]))",
    re.IGNORECASE,
)
_ARRAY_LITERAL_RE = re.compile(
    r"\[\s*(-?(?:0x[0-9a-fA-F]+|0b[01]+|\d+)(?:\s*,\s*-?(?:0x[0-9a-fA-F]+|0b[01]+|\d+))*)\s*\]",
    re.IGNORECASE,
)
_FLOAT_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+\.\d+)(?![A-Za-z0-9_])")
_RECURRENCE_CUE_RE = re.compile(r"\b(?:f|fib|a|t|p)\(\s*\d+\s*\)\s*=", re.I)
_EQ_CMP_RE = re.compile(r"(?:==|!=|\bequal to\b)", re.I)
_FORMAT_CUE_RE = re.compile(r"\b(?:hex|hexadecimal|bool|boolean|true|false|json|even|flag)\b", re.I)


def _parse_int_literal(tok: str) -> int:
    s = tok.strip().lower()
    neg = s.startswith("-")
    if neg:
        s = s[1:]
    if s.startswith("0x"):
        v = int(s, 16)
    elif s.startswith("0b"):
        v = int(s, 2)
    else:
        v = int(s, 10)
    return -v if neg else v


def _is_syntactic_literal_constant(
    prompt: str,
    tok: str,
    start: int,
    end: int,
    *,
    allow_bitwise_mask_as_arg: bool = False,
) -> bool:
    """Return True if integer token at `[start:end]` is a syntactic literal constant."""
    before_2 = prompt[max(0, start - 2) : start]
    before_4 = prompt[max(0, start - 4) : start]
    before_16 = prompt[max(0, start - 16) : start].lower()
    after_12 = prompt[end : end + 12]
    norm_tok = tok.lower()

    if before_2.endswith("^") or before_2.endswith("**"):
        return True
    if norm_tok in _SMALL_COEFF_TOKS and re.match(r"\s*\*", after_12):
        return True
    if not allow_bitwise_mask_as_arg and (
        _BITWISE_PREFIX_RE.search(before_4) or re.search(r"\bmod\s+$", before_16)
    ):
        return True
    if _TYPE_DIM_SUFFIX_RE.match(after_12) or (
        norm_tok in ("1", "2", "3") and _POSITIONAL_NOUN_RE.match(after_12)
    ):
        return True
    if norm_tok == "1" and before_4.rstrip().endswith("-") and after_12.lstrip().startswith(")"):
        return True
    if re.match(r"\s*\+\s*2\s*\+", after_12) and norm_tok == "1":
        return True
    if norm_tok == "2" and re.match(r"\s*\+\s*\.\.\.", after_12):
        return True
    if (
        norm_tok in ("0", "1")
        and before_16.endswith("from ")
        and re.match(r"\s+to\b", after_12, re.I)
    ):
        return True
    return norm_tok in _ANCHOR_LITERAL_TOKS and bool(_ANCHOR_PREFIX_RE.search(before_16))


def _substitute_args(
    prompt: str,
    token_matches: list[re.Match[str]],
    *,
    skip_literals: bool,
    var_names: tuple[str, ...] = ("a", "b", "c", "d"),
    reuse_identical: bool = True,
) -> tuple[str, list[int]]:
    arg_vals: list[int] = []
    val_to_var: dict[int, str] = {}
    rebuilt_parts: list[str] = []
    cursor = 0
    for m in token_matches:
        tok = m.group(1)
        start, end = m.span(1)
        if skip_literals and _is_syntactic_literal_constant(prompt, tok, start, end):
            continue
        val = _parse_int_literal(tok)
        if reuse_identical and val in val_to_var:
            vname = val_to_var[val]
        elif len(arg_vals) < len(var_names):
            vname = var_names[len(arg_vals)]
            val_to_var[val] = vname
            arg_vals.append(val)
        else:
            continue
        rebuilt_parts.append(prompt[cursor:start])
        rebuilt_parts.append(vname)
        cursor = end
    rebuilt_parts.append(prompt[cursor:])
    return "".join(rebuilt_parts), arg_vals


def _pack_array_bytes(elems: list[int], elem_kind: str) -> bytes:
    if elem_kind == "u8":
        return bytes(v & 0xFF for v in elems)
    if elem_kind == "i64":
        return b"".join(struct.pack("<q", _i64(v)) for v in elems)
    return b"".join(struct.pack("<i", _i32(v)) for v in elems)


def _strip_format_clauses(symbolic: str) -> str:
    symbolic = re.sub(r"\s*Answer true or false\.?", "", symbolic, flags=re.IGNORECASE)
    symbolic = re.sub(r"\s*in hex(?:adecimal)?\.?", "", symbolic, flags=re.IGNORECASE)
    symbolic = re.sub(
        r"Return JSON object for\s+(.+?)\s+with even flag\.?",
        r"Return i32 \1.",
        symbolic,
        flags=re.IGNORECASE,
    )
    return symbolic.strip()


def _detect_output_format(low: str) -> str:
    if "json" in low and "even" in low:
        return "json_even"
    if "in hex" in low or "hexadecimal" in low:
        return "hex"
    if "true or false" in low:
        return "bool"
    return "int"


_RANGE_BEFORE_BRACKET_RE = re.compile(
    r"\b(?:range|interval|bounds?|between|closed|open|clamped\s+to|into)\s+$", re.I
)
_SYMBOLIC_SLICE_RE = re.compile(
    r"\(\s*ptr(?:_[a-z0-9]+)?\s*(?:,\s*([a-z_][a-z0-9_]*)\s*)?(?:,\s*([a-z_][a-z0-9_]*)\s*)?(?:,\s*([a-z_][a-z0-9_]*)\s*)?\)",
    re.I,
)
_SYMBOLIC_MEM_WORD_RE = re.compile(r"\b(?:slice|array|buffer|linear[- ]memory|in[- ]place)\b", re.I)
_SYMBOLIC_PAIR_VARS_RE = re.compile(
    r"\b(?:two|pair\s+of)\s+(?:signed\s+|unsigned\s+)?(?:64-bit\s+|32-bit\s+|IEEE\s+)?(?:f32|i64|i32|float|integers?|numbers?)\s+([a-z_][a-z0-9_]*)\s+and\s+([a-z_][a-z0-9_]*)\b",
    re.I,
)
_SYMBOLIC_TWO_VARS_RE = re.compile(
    r"\b(?:signed\s+|unsigned\s+)?(?:64-bit\s+|32-bit\s+|IEEE\s+)?(?:f32|i64|i32|integer|int|float)\s+([a-z])\s+(?:and|with)\s+([a-z])\b",
    re.I,
)
_SYMBOLIC_TUPLE_RE = re.compile(
    r"\bgiven\s*\(\s*([a-z_][a-z0-9_]*(?:\s*,\s*[a-z_][a-z0-9_]*){0,3})\s*\)", re.I
)
_SYMBOLIC_SINGLE_VAR_RE = re.compile(
    r"\b(?:signed\s+|unsigned\s+)?(?:32-bit\s+|64-bit\s+|IEEE\s+)?(?:f32|i64|i32|integer|int|float)\s+(?:value\s+)?([a-z])\b",
    re.I,
)
_EXPLICIT_F32_TYPE_RE = re.compile(r"\b(?:f32|ieee\s+f32|floating\s+point|float)\b", re.I)
_SCALAR_TYPE = r"(?:f32|float|i32|int32|i64|int64|(?:32|64)-bit\s+(?:(?:un)?signed\s+)?integers?|integers?|int)"
_RESULT_DECL_RE = re.compile(
    rf"\b(?:return(?:s|ing)?|(?:result|output)\s+(?:is|as)|to|in|as)\s+(?:an?\s+)?({_SCALAR_TYPE})\b",
    re.I,
)
_EXPRESSION_CLAUSE_RE = re.compile(
    r"\b(?:return(?:s|ing)?|if|when)\b|(?<=,)\s*(?:compute|convert)\b", re.I
)
_SCALAR_LITERAL = r"[+-]?(?:0x[0-9a-f]+|0b[01]+|(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?)"
_BINDING_RE = re.compile(rf"\b([a-z_]\w*)\s*=\s*({_SCALAR_LITERAL})(?!\w|\.\d)", re.I)
_BINDING_CLAUSE_RE = re.compile(
    rf"\b(?:where|with)\s+({_BINDING_RE.pattern}"
    rf"(?:\s*(?:,\s*(?:and\s+)?|\band\s+){_BINDING_RE.pattern})*)",
    re.I,
)
_NAME = rf"\b(?!(?:{_SCALAR_TYPE}|return(?:s|ing)?|where|with|and)\b)[a-z_]\w*"
_DECLARED_NAME = rf"{_NAME}(?:\s*=\s*{_SCALAR_LITERAL}(?!\w|\.\d))?"
_DECLARED_LIST = (
    rf"{_DECLARED_NAME}(?:\s*,\s*{_DECLARED_NAME})*(?:\s*,?\s*\band\s+{_DECLARED_NAME})?"
)
_DECLARED_EXPRESSION = rf"(?:\s*(?:==|!=|<=|>=|[-+*/%^&|<>])\s*{_DECLARED_NAME})*"
_INPUT_DECL_RE = re.compile(
    rf"\b({_SCALAR_TYPE})\s+(?:(?:arguments?|inputs?|values?|numbers?|operands?)\s+)?"
    rf"(?:\(\s*)?({_DECLARED_LIST}{_DECLARED_EXPRESSION})",
    re.I,
)
_DECLARED_NAME_RE = re.compile(_DECLARED_NAME, re.I)


def _scalar_type(text: str) -> str:
    if text.lower() in ("f32", "float"):
        return "f32"
    return "i64" if "64" in text else "i32"


def _declared_inputs(prompt: str) -> list[dict[str, Any]]:
    expression = _EXPRESSION_CLAUSE_RE.search(prompt)
    binding_text = prompt
    if expression is not None:
        binding_text = ";".join(
            [
                prompt[: expression.start()],
                *(clause[1] for clause in _BINDING_CLAUSE_RE.finditer(prompt, expression.end())),
            ]
        )
    bindings: dict[str, str] = {}
    for match in _BINDING_RE.finditer(binding_text):
        bindings.setdefault(match[1].lower(), match[2])

    # Preserve clause boundaries so a result label cannot join an input list.
    input_text = _EXPRESSION_CLAUSE_RE.sub(";", _RESULT_DECL_RE.sub(";", prompt))
    inputs: dict[str, dict[str, Any]] = {}
    for declaration in _INPUT_DECL_RE.finditer(input_text):
        scalar_type = _scalar_type(declaration[1])
        names = [
            name[0].partition("=")[0].strip().lower()
            for name in _DECLARED_NAME_RE.finditer(declaration[2])
        ]
        if len(names) == 1 and len(names[0]) != 1 and names[0] not in bindings:
            continue
        for name in names:
            value: int | float | None = None
            literal = bindings.get(name)
            if literal is not None:
                try:
                    if scalar_type == "f32":
                        if literal.lower().lstrip("-+").startswith(("0x", "0b")):
                            value = _parse_int_literal(literal.lstrip("+"))
                        else:
                            value = float(literal)
                        value = struct.unpack("<f", struct.pack("<f", value))[0]
                        if not math.isfinite(value):
                            value = None
                    else:
                        integer = _parse_int_literal(literal.lstrip("+"))
                        value = _i32(integer) if scalar_type == "i32" else _i64(integer)
                except (ValueError, OverflowError):
                    value = None
            inputs.setdefault(name, {"type": scalar_type, "value": value})
    return list(inputs.values())


def _infer_symbolic_spec_interface(
    prompt: str,
    *,
    iter_locals: int,
    out_fmt: str,
    explicit_result: str | None,
) -> InferredInterface | None:
    """Conservatively infer interface for explicit symbolic API specs (`(ptr, len)`, `f32 a and b`, etc.).

    Returns None for concrete-value prompts (e.g. `Compute 7 * 8`, `[1, 2, 3]`) so existing
    concrete-operand behavior is unchanged.
    """
    low = prompt.lower()
    min_mem_locs = max(3, int(iter_locals))

    # A. Explicit linear-memory `(ptr, ...)` symbolic slice specification
    sm = _SYMBOLIC_SLICE_RE.search(prompt)
    if sm and _SYMBOLIC_MEM_WORD_RE.search(prompt):
        extra_names = [g for g in sm.groups() if g]
        n_params = min(4, 1 + len(extra_names))
        param_types = ["i32"] * n_params
        rtype = explicit_result or "i32"
        locs = ["i32"] * min_mem_locs
        typed_args: list[dict[str, Any]] = [{"type": "i32", "value": None} for _ in range(n_params)]
        return InferredInterface(
            spec_prompt=prompt.strip(),
            param_types=param_types,
            result_type=rtype,
            locs=locs,
            has_memory=True,
            sig_id=canonical_sig_id(param_types, rtype, locs, True),
            typed_args=typed_args,
            memory_hex=None,
            output_format=out_fmt,
        )

    typed_args = _declared_inputs(prompt)
    if typed_args:
        param_types = [arg["type"] for arg in typed_args]
        rtype = explicit_result or param_types[0]
        locs = ["i32"] * max(0, int(iter_locals)) if _ITERATIVE_HINT_RE.search(prompt) else []
        return InferredInterface(
            spec_prompt=prompt.strip(),
            param_types=param_types,
            result_type=rtype,
            locs=locs,
            has_memory=False,
            sig_id=canonical_sig_id(param_types, rtype, locs, False),
            typed_args=typed_args,
            memory_hex=None,
            output_format=out_fmt,
        )
    # Only enter scalar symbolic path when prompt uses symbolic type/signature wording
    # An arithmetic type specified with "in" also applies to implicit operands.
    input_text = _RESULT_DECL_RE.sub(
        lambda match: match[0] if match[0].lower().startswith("in ") else "", prompt
    )
    is_f32_sym = bool(_EXPLICIT_F32_TYPE_RE.search(input_text)) and not _INT_SQRT_RE.search(prompt)
    is_i64_sym = bool(_SCALAR_I64_RE.search(input_text))
    has_tuple = _SYMBOLIC_TUPLE_RE.search(prompt)
    has_pair = _SYMBOLIC_PAIR_VARS_RE.search(prompt) or _SYMBOLIC_TWO_VARS_RE.search(prompt)
    has_single = _SYMBOLIC_SINGLE_VAR_RE.search(prompt)
    has_ab_expr = bool(re.search(r"\b[ab]\b", prompt)) and bool(
        re.search(r"\ba\b", prompt) and re.search(r"\bb\b", prompt)
    )
    if _FLOAT_TOKEN_RE.search(prompt) and not (has_tuple or has_pair or has_single or has_ab_expr):
        return None
    has_sym_i32_expr = bool(
        re.search(r"\|\s*[abx]\s*[-+^]\s*[abx]?\s*\||\b[abx]\s*[\^&|*/+-]\s*[abx]\b", prompt)
        or has_tuple
        or re.search(
            r"\b(?:given|for)\s+(?:signed\s+|unsigned\s+)?(?:32-bit\s+|64-bit\s+)?(?:integer|int|i32|i64|f32)\s+[a-z]\b",
            low,
        )
        or (re.search(r"\b(?:integer|int|i32|i64|f32)\s+x\b", low))
    )

    if not (is_f32_sym or is_i64_sym or has_tuple or has_sym_i32_expr):
        return None
    # Guard against concrete arithmetic prompts like "Compute 7 * 8" or "Add 12 and 30".
    if not (has_tuple or has_pair or has_single or has_ab_expr) and not (is_f32_sym or is_i64_sym):
        return None

    # Determine variable count conservatively
    if has_tuple:
        n_vars = len([v.strip() for v in has_tuple.group(1).split(",") if v.strip()])
    elif has_pair or (has_ab_expr and not re.search(r"\bx\b", low)):
        n_vars = 2
    elif has_ab_expr and re.search(r"\b(?:a\s*,\s*b\s*,\s*c|a\b.*\bb\b.*\bc\b)", low):
        n_vars = 3
    elif re.search(
        r"\b(?:x\s+and\s+k|x\b.*\bby\s+k\b|\(\s*1\s*<<\s*k\s*\)|left\s+by\s+k\b|right\s+by\s+k\b)",
        low,
    ) or re.search(r"\b(?:unsigned\s+a\).*\(unsigned\s+b\)|signed\s+a\b.*\bsigned\s+b\b)", low):
        n_vars = 2
    elif has_single or re.search(r"\b(?:integer|int|i32|i64|f32)\s+(?:value\s+)?x\b", low):
        n_vars = 1
    else:
        return None

    n_vars = max(1, min(4, n_vars))
    ptype = "f32" if is_f32_sym else "i64" if is_i64_sym else "i32"
    rtype = explicit_result or ptype
    param_types = [ptype] * n_vars
    locs = ["i32"] * max(0, int(iter_locals)) if _ITERATIVE_HINT_RE.search(prompt) else []
    typed_args = [{"type": ptype, "value": None} for _ in range(n_vars)]
    return InferredInterface(
        spec_prompt=prompt.strip(),
        param_types=param_types,
        result_type=rtype,
        locs=locs,
        has_memory=False,
        sig_id=canonical_sig_id(param_types, rtype, locs, False),
        typed_args=typed_args,
        memory_hex=None,
        output_format=out_fmt,
    )


def infer_interface_from_prompt(
    prompt: str,
    *,
    iter_locals: int = 4,
    neural_extractor: NeuralInterfaceExtractor | None = None,
    hidden_states: Any | None = None,
) -> InferredInterface:
    """Autonomous, task-agnostic interface inference from raw prompt text (+ optional `H_split`).

    Zero gold IR, zero expected answers, zero task lookup tables.
    """
    low = prompt.lower()
    out_fmt = _detect_output_format(low)
    min_mem_locs = max(3, int(iter_locals))
    result_decl = _RESULT_DECL_RE.search(prompt)
    explicit_result = _scalar_type(result_decl[1]) if result_decl else None

    # Optional neural H_split prediction (used ONLY as a conservative refinement)
    npred: NeuralInterfacePrediction | None = None
    if neural_extractor is not None and hidden_states is not None:
        npred = neural_extractor.predict(hidden_states)
        if out_fmt == "int" and npred.output_format_prob >= 0.85 and _FORMAT_CUE_RE.search(prompt):
            out_fmt = npred.output_format

    # 1. Check inline arrays `[x1, x2, ...]` (1 or 2 arrays; i32 / u8 / i64), ignoring numeric ranges like `range [0, 10]`.
    arr_matches = [
        m
        for m in _ARRAY_LITERAL_RE.finditer(prompt)
        if not _RANGE_BEFORE_BRACKET_RE.search(prompt[max(0, m.start() - 24) : m.start()])
    ]
    if arr_matches:
        elem_kind = (
            "u8"
            if _BYTE_ARRAY_RE.search(prompt)
            else ("i64" if _I64_ARRAY_RE.search(prompt) else "i32")
        )
        arr_elems = [
            [_parse_int_literal(x) for x in m.group(1).split(",")] for m in arr_matches[:2]
        ]
        locs = ["i32"] * min_mem_locs

        if len(arr_elems) == 2:
            b0 = _pack_array_bytes(arr_elems[0], elem_kind)
            pad_len = (4 - (len(b0) % 4)) % 4
            offset_b = len(b0) + pad_len
            b1 = _pack_array_bytes(arr_elems[1], elem_kind)
            mem_hex = (b0 + (b"\x00" * pad_len) + b1).hex()
            label_t = {"u8": "u8", "i64": "i64", "i32": "i32"}[elem_kind]
            cleaned = _ARRAY_LITERAL_RE.sub(f"{label_t} slice", prompt, count=2)
            cleaned = _strip_format_clauses(cleaned)
            if len(arr_elems[0]) == len(arr_elems[1]) and _TWO_ARRAY_ELEMENTWISE_RE.search(prompt):
                param_types = ["i32", "i32", "i32"]
                typed_args = [
                    {"type": "i32", "value": 0},
                    {"type": "i32", "value": offset_b},
                    {"type": "i32", "value": len(arr_elems[0])},
                ]
            else:
                param_types = ["i32", "i32", "i32", "i32"]
                typed_args = [
                    {"type": "i32", "value": 0},
                    {"type": "i32", "value": len(arr_elems[0])},
                    {"type": "i32", "value": offset_b},
                    {"type": "i32", "value": len(arr_elems[1])},
                ]
            rtype = explicit_result or (
                "i64" if elem_kind == "i64" and "count" not in low else "i32"
            )
            return InferredInterface(
                spec_prompt=f"Return {rtype} result for: {cleaned}",
                param_types=param_types,
                result_type=rtype,
                locs=locs,
                has_memory=True,
                sig_id=canonical_sig_id(param_types, rtype, locs, True),
                typed_args=typed_args,
                memory_hex=mem_hex,
                output_format=out_fmt,
            )

        # Single inline array (+ optional extra scalar parameter outside `[...]`)
        m0 = arr_matches[0]
        elems0 = arr_elems[0]
        mem_hex = _pack_array_bytes(elems0, elem_kind).hex()
        label_t = {"u8": "u8", "i64": "i64", "i32": "i32"}[elem_kind]
        placeholder = "__VC_SLICE_0__"
        masked_prompt = prompt[: m0.start()] + placeholder + prompt[m0.end() :]
        outside_matches = list(_INT_TOKEN_RE.finditer(masked_prompt))
        scalar_matches = [
            om
            for om in outside_matches
            if not _is_syntactic_literal_constant(
                masked_prompt,
                om.group(1),
                om.span(1)[0],
                om.span(1)[1],
                allow_bitwise_mask_as_arg=False,
            )
            and masked_prompt[max(0, om.start() - 10) : om.start()] != "__VC_SLICE_"
        ]
        # Avoid grabbing the `0` inside `__VC_SLICE_0__`
        scalar_matches = [
            om
            for om in scalar_matches
            if not (
                om.start() >= len("__VC_SLICE_")
                and masked_prompt[om.start() - len("__VC_SLICE_") : om.start()] == "__VC_SLICE_"
            )
        ]
        # Keep only scalar values clearly used as comparison/target/factor args (skip count descriptions like "2nd")
        if scalar_matches:
            sm_list = scalar_matches[:2]
            sub_outside, extra_vals = _substitute_args(
                masked_prompt,
                sm_list,
                skip_literals=False,
                var_names=("c", "d"),
                reuse_identical=False,
            )
            cleaned = sub_outside.replace(placeholder, f"{label_t} slice (ptr, len)")
            param_types = ["i32"] * (2 + len(extra_vals))
            typed_args = [
                {"type": "i32", "value": 0},
                {"type": "i32", "value": len(elems0)},
                *[{"type": "i32", "value": _i32(v)} for v in extra_vals],
            ]
        else:
            cleaned = masked_prompt.replace(placeholder, f"{label_t} slice (ptr, len)")
            param_types = ["i32", "i32"]
            typed_args = [{"type": "i32", "value": 0}, {"type": "i32", "value": len(elems0)}]

        cleaned = _strip_format_clauses(cleaned)
        rtype = explicit_result or ("i64" if elem_kind == "i64" and "count" not in low else "i32")
        return InferredInterface(
            spec_prompt=f"Return {rtype} result for: {cleaned}",
            param_types=param_types,
            result_type=rtype,
            locs=locs,
            has_memory=True,
            sig_id=canonical_sig_id(param_types, rtype, locs, True),
            typed_args=typed_args,
            memory_hex=mem_hex,
            output_format=out_fmt,
        )

    # 1b. Symbolic API specs (`slice (ptr, len)`, `two f32 numbers a and b`, `range [0, 10]`, etc.)
    sym_iface = _infer_symbolic_spec_interface(
        prompt,
        iter_locals=iter_locals,
        out_fmt=out_fmt,
        explicit_result=explicit_result,
    )
    if sym_iface is not None:
        return sym_iface

    # 2. Scalar f32 detection (explicit decimals or `f32`/`float`, excluding integer `isqrt`)
    float_matches = list(_FLOAT_TOKEN_RE.finditer(prompt))
    if not _INT_SQRT_RE.search(prompt) and float_matches:
        var_names = ("a", "b", "c", "d")
        fvals: list[float] = []
        parts: list[str] = []
        cur = 0
        for fm in float_matches[:4]:
            fvals.append(float(fm.group(1)))
            parts.append(prompt[cur : fm.start(1)])
            parts.append(var_names[len(fvals) - 1])
            cur = fm.end(1)
        parts.append(prompt[cur:])
        symbolic = _strip_format_clauses("".join(parts))
        param_types = ["f32"] * len(fvals)
        rtype = explicit_result or "f32"
        typed_args = [
            {"type": "f32", "value": float(struct.unpack("<f", struct.pack("<f", v))[0])}
            for v in fvals
        ]
        locs_f: list[str] = []
        if npred is not None and npred.needs_locals_prob >= 0.65 and npred.n_locals > 0:
            locs_f = ["i32"] * npred.n_locals
        return InferredInterface(
            spec_prompt=symbolic,
            param_types=param_types,
            result_type=rtype,
            locs=locs_f,
            has_memory=False,
            sig_id=canonical_sig_id(param_types, rtype, locs_f, False),
            typed_args=typed_args,
            memory_hex=None,
            output_format=out_fmt,
        )

    # 3. Scalar integer (`i32` / `i64`) operand extraction (supports hex/bin/dec!)
    token_matches = list(_INT_TOKEN_RE.finditer(prompt))
    reuse_same = not bool(_EQ_CMP_RE.search(prompt))
    symbolic, arg_vals = _substitute_args(
        prompt, token_matches, skip_literals=True, reuse_identical=reuse_same
    )
    if not arg_vals and token_matches:
        symbolic, arg_vals = _substitute_args(
            prompt, token_matches, skip_literals=False, reuse_identical=reuse_same
        )
    symbolic = _strip_format_clauses(symbolic)
    is_i64 = bool(
        _SCALAR_I64_RE.search(_RESULT_DECL_RE.sub("", prompt))
        or any(v > 0xFFFFFFFF or v < -0x80000000 for v in arg_vals)
    )
    ptype = "i64" if is_i64 else "i32"
    rtype = explicit_result or ptype
    param_types = [ptype] * (len(arg_vals) or 2)
    locs = ["i32"] * max(0, int(iter_locals)) if _ITERATIVE_HINT_RE.search(prompt) else []

    # Conservative neural H_split local-allocation upgrade (never shrinks syntactic locals)
    if npred is not None and npred.needs_locals_prob >= 0.65 and npred.n_locals > len(locs):
        locs = ["i32"] * npred.n_locals

    typed_args = (
        [{"type": "i64", "value": _i64(v)} for v in arg_vals]
        if is_i64
        else [{"type": "i32", "value": _i32(v)} for v in arg_vals]
    )
    if not typed_args:
        typed_args = [{"type": ptype, "value": None} for ptype in param_types]
    return InferredInterface(
        spec_prompt=symbolic,
        param_types=param_types,
        result_type=rtype,
        locs=locs,
        has_memory=False,
        sig_id=canonical_sig_id(param_types, rtype, locs, False),
        typed_args=typed_args,
        memory_hex=None,
        output_format=out_fmt,
    )


def interface_from_public_cases(
    cases: Sequence[Mapping[str, Any]],
    *,
    param_types: Sequence[str] | None = None,
    result_type: str | None = None,
    has_memory: bool | None = None,
) -> dict[str, Any]:
    """Build SDK keyword arguments from consistent typed caller examples.

    Checks explicit fields against every example. Only type tags and memory
    presence are used. Omitted memory fields leave prompt inference available.
    No argument values, expected results, permissions or scratch slots are copied.
    """
    if not cases:
        raise ValueError("at least one typed public case is required")

    def scalar_type(field: Any) -> str:
        tag = field.get("type") if isinstance(field, Mapping) else None
        if tag not in ("i32", "i64", "f32", "f64"):
            raise ValueError("expected a typed scalar in public case")
        return str(tag)

    contract: dict[str, Any] = {}
    if param_types is not None:
        contract["param_types"] = list(param_types)
    if result_type is not None:
        contract["result_type"] = result_type
    if has_memory is not None:
        contract["has_memory"] = has_memory
    for index, case in enumerate(cases):
        args = case.get("args")
        if not isinstance(args, (list, tuple)):
            raise ValueError(f"missing typed arguments in public case {index}")
        observed: dict[str, Any] = {
            "param_types": [scalar_type(arg) for arg in args],
            "result_type": scalar_type(case.get("expect")),
        }
        if case.get("memory_hex") is not None or case.get("expect_memory_hex") is not None:
            observed["has_memory"] = True
        for key, value in observed.items():
            if contract.setdefault(key, value) != value:
                raise ValueError(f"conflicting {key} in public case {index}")
    return contract
