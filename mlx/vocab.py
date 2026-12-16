"""Canonical discrete token vocabulary and stack-state masking for VectorCompiler.

Exact 1:1 mirror of ``crates/vc-ir/src/tokens.rs``. Every sequence generated under
``StackMaskState`` is statically guaranteed to pass Rust ``vc_ir::validate_module``
and lower to WebAssembly without traps or stack errors.
"""

from __future__ import annotations

VOCAB_SIZE = 31
EMBEDDING_DIM = 256
MAX_TOKEN_PARAMS = 4

I32_CONST_TABLE = (0, 1, 2, -1, 3, 4, 8, 10, 16, 42)

VOCAB_NAMES: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "return",
    "local_get_0",
    "local_get_1",
    "local_get_2",
    "local_get_3",
    "i32_const_0",
    "i32_const_1",
    "i32_const_2",
    "i32_const_-1",
    "i32_const_3",
    "i32_const_4",
    "i32_const_8",
    "i32_const_10",
    "i32_const_16",
    "i32_const_42",
    "i32_add",
    "i32_sub",
    "i32_mul",
    "i32_xor",
    "i32_and",
    "i32_or",
    "i32_shl",
    "i32_shr_s",
    "i32_eq",
    "i32_eqz",
    "i32_lt_s",
    "i32_gt_s",
    "select",
    "drop",
)

NAME_TO_ID: dict[str, int] = {name: i for i, name in enumerate(VOCAB_NAMES)}

PAD_ID = 0
BOS_ID = 1
RETURN_ID = 2

# (pops, pushes) for tokens 3..30; None for <pad>, <bos>, return.
STACK_EFFECTS: dict[int, tuple[int, int]] = {
    **{i: (0, 1) for i in range(3, 17)},  # local_get_0..3, i32_const_*
    **{i: (2, 1) for i in (17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28)},
    26: (1, 1),  # i32_eqz
    29: (3, 1),  # select
    30: (1, 0),  # drop
}

_CONST_TO_ID: dict[int, int] = {v: 7 + idx for idx, v in enumerate(I32_CONST_TABLE)}


class StackMaskState:
    """Finite-horizon stack automaton matching ``vc_ir::tokens::StackMaskState``."""

    def __init__(self, num_params: int, max_body_tokens: int) -> None:
        if not (0 <= num_params <= MAX_TOKEN_PARAMS):
            raise ValueError(f"num_params must be in 0..={MAX_TOKEN_PARAMS}, got {num_params}")
        self.num_params = num_params
        self.max_body_tokens = max(2, max_body_tokens)
        self.stack_depth = 0
        self.steps_taken = 0
        self.finished = False

    def is_finished(self) -> bool:
        return self.finished

    def valid_mask(self) -> list[bool]:
        mask = [False] * VOCAB_SIZE
        if self.finished:
            return mask

        rem_non_return = max(0, (self.max_body_tokens - 1) - self.steps_taken)
        if self.stack_depth == 1:
            mask[RETURN_ID] = True
        if rem_non_return == 0:
            return mask

        rem_after = rem_non_return - 1
        for tok_id in range(3, VOCAB_SIZE):
            if 3 <= tok_id <= 6 and (tok_id - 3) >= self.num_params:
                continue
            pops, pushes = STACK_EFFECTS[tok_id]
            if self.stack_depth < pops:
                continue
            next_depth = self.stack_depth - pops + pushes
            reachable = (next_depth >= 1 and next_depth - 1 <= rem_after) or (
                next_depth == 0 and rem_after >= 1
            )
            mask[tok_id] = reachable
        return mask

    def step(self, tok_id: int) -> bool:
        mask = self.valid_mask()
        if not (0 <= tok_id < VOCAB_SIZE) or not mask[tok_id]:
            raise ValueError(
                f"token {tok_id} is masked out (depth={self.stack_depth}, steps={self.steps_taken})"
            )
        if tok_id == RETURN_ID:
            self.steps_taken += 1
            self.finished = True
            return True
        pops, pushes = STACK_EFFECTS[tok_id]
        self.stack_depth = self.stack_depth - pops + pushes
        self.steps_taken += 1
        return False


def encode_vcir_module(module: dict) -> list[int]:
    """Encode a JSON Program IR v2 module dict into body token IDs ending with RETURN_ID."""
    body = module["func"]["body"]
    tokens: list[int] = []
    for instr in body:
        op = instr["op"]
        if op == "return":
            tokens.append(RETURN_ID)
        elif op == "local_get":
            idx = int(instr["index"])
            if not (0 <= idx < MAX_TOKEN_PARAMS):
                raise ValueError(f"local_get index {idx} out of token range")
            tokens.append(3 + idx)
        elif op == "i32_const":
            val = int(instr["value"])
            if val not in _CONST_TO_ID:
                raise ValueError(f"i32_const {val} not in I32_CONST_TABLE")
            tokens.append(_CONST_TO_ID[val])
        else:
            if op not in NAME_TO_ID:
                raise ValueError(f"op {op!r} not in token vocabulary")
            tokens.append(NAME_TO_ID[op])
    return tokens


def decode_tokens_to_names(tokens: list[int]) -> list[str]:
    out: list[str] = []
    for t in tokens:
        if t == BOS_ID:
            continue
        out.append(VOCAB_NAMES[t])
        if t == RETURN_ID:
            break
    return out
