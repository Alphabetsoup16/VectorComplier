"""DFlash-style parallel block speculative decoding with exact greedy parity (Wave 5 Pillar #1).

Zero mandatory third-party dependencies (Python stdlib; accepts plain Python
sequences or NumPy arrays for logits/masks). Verifies ``B`` parallel drafted
Macro-IR tokens in a single parallel verifier forward pass plus exact
stack-automaton mask checks, emitting up to ``B + 1`` tokens per round while
guaranteeing **100% bit-identical greedy output** to standard step-by-step
masked autoregressive decoding.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any

from .adaptive_spec import AdaptiveDraftController, MacroPrefixMotifTable


@dataclass(frozen=True, slots=True)
class BlockDraftConfig:
    """Configuration for DFlash-style parallel block speculative decoding."""

    block_size: int = 8
    max_seq_len: int = 160
    vocab_size: int = 160
    bos_id: int = 1
    eos_id: int = 0

    def __post_init__(self) -> None:
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")
        if self.max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {self.max_seq_len}")
        if self.vocab_size < 2:
            raise ValueError(f"vocab_size must be >= 2, got {self.vocab_size}")
        if not (0 <= self.bos_id < self.vocab_size):
            raise ValueError(f"bos_id ({self.bos_id}) out of range [0, {self.vocab_size})")
        if not (0 <= self.eos_id < self.vocab_size):
            raise ValueError(f"eos_id ({self.eos_id}) out of range [0, {self.vocab_size})")


@dataclass(frozen=True, slots=True)
class BlockVerifyStep:
    """Result of verifying a single parallel draft block."""

    emitted_tokens: tuple[int, ...]
    accepted_draft_tokens: int
    drafted_tokens: int
    stopped: bool
    bonus_emitted: bool


@dataclass(frozen=True, slots=True)
class BlockSpeculativeResult:
    """Summary of a complete block-speculative decoding run."""

    token_ids: tuple[int, ...]
    rounds: int
    drafted_tokens: int
    accepted_tokens: int
    accept_rate: float
    emitted_per_round: float
    stop_reason: str = "eos"
    motif_hits: int = 0
    motif_accepted_tokens: int = 0


def masked_greedy_argmax(
    logits: Sequence[float] | Any,
    valid_mask: Sequence[bool] | Any | None = None,
) -> int:
    """Return exact greedy argmax over valid tokens (smallest token ID breaks ties)."""
    n = len(logits)
    if n == 0:
        raise ValueError("logits must be non-empty")
    if valid_mask is not None and len(valid_mask) != n:
        raise ValueError(f"valid_mask length ({len(valid_mask)}) != logits length ({n})")

    best_idx = -1
    best_val = -math.inf
    for idx in range(n):
        if valid_mask is not None and not bool(valid_mask[idx]):
            continue
        val = float(logits[idx])
        if math.isnan(val):
            continue
        if best_idx < 0 or val > best_val:
            best_idx = idx
            best_val = val

    if best_idx < 0:
        raise ValueError("No valid finite token available under valid_mask")
    return best_idx


def verify_block_greedy(
    prefix: Sequence[int],
    draft_tokens: Sequence[int],
    *,
    verifier_fn: Callable[[Sequence[int]], Sequence[Sequence[float]]],
    mask_fn: Callable[[Sequence[int]], Sequence[bool] | None] | None = None,
    eos_id: int | None = 0,
    stop_token_ids: Collection[int] = (),
    max_emit: int | None = None,
) -> BlockVerifyStep:
    """Verify ``B`` parallel draft tokens in ONE verifier pass with exact greedy parity.

    ``verifier_fn(seq)`` receives ``tuple(prefix) + tuple(draft_tokens)`` and must
    return ``B + 1`` logit vectors corresponding to positions
    ``len(prefix) .. len(prefix) + B`` (i.e. ``logits[j]`` predicts the token
    following ``prefix + draft_tokens[:j]``).

    Guarantees 100% bit-identical greedy output compared to autoregressive masked
    decoding: emits up to ``B + 1`` tokens when all ``B`` draft tokens match the
    masked verifier argmax, or stops immediately after emitting the exact verifier
    correction at the first mismatch (or on any stop/EOS token).
    """
    draft = tuple(int(t) for t in draft_tokens)
    b = len(draft)
    if max_emit is not None and max_emit <= 0:
        return BlockVerifyStep(
            emitted_tokens=(),
            accepted_draft_tokens=0,
            drafted_tokens=b,
            stopped=False,
            bonus_emitted=False,
        )

    stops: set[int] = {int(s) for s in stop_token_ids}
    if eos_id is not None:
        stops.add(int(eos_id))

    working = [int(t) for t in prefix]
    full_input = tuple(working) + draft
    block_logits = verifier_fn(full_input)
    if len(block_logits) < b + 1:
        raise ValueError(
            f"verifier_fn must return at least {b + 1} logit rows for {b} draft tokens, "
            f"got {len(block_logits)}"
        )

    emitted: list[int] = []
    accepted = 0
    stopped = False
    bonus_emitted = False

    for j in range(b):
        if max_emit is not None and len(emitted) >= max_emit:
            return BlockVerifyStep(
                emitted_tokens=tuple(emitted),
                accepted_draft_tokens=accepted,
                drafted_tokens=b,
                stopped=False,
                bonus_emitted=False,
            )
        mask_j = mask_fn(working) if mask_fn is not None else None
        v_tok = masked_greedy_argmax(block_logits[j], mask_j)
        emitted.append(v_tok)
        working.append(v_tok)

        if v_tok == draft[j]:
            accepted += 1
            if v_tok in stops:
                stopped = True
                return BlockVerifyStep(
                    emitted_tokens=tuple(emitted),
                    accepted_draft_tokens=accepted,
                    drafted_tokens=b,
                    stopped=True,
                    bonus_emitted=False,
                )
        else:
            if v_tok in stops:
                stopped = True
            return BlockVerifyStep(
                emitted_tokens=tuple(emitted),
                accepted_draft_tokens=accepted,
                drafted_tokens=b,
                stopped=stopped,
                bonus_emitted=False,
            )

    # All B draft tokens matched without hitting a stop token -> emit bonus token (B + 1).
    if max_emit is None or len(emitted) < max_emit:
        mask_bonus = mask_fn(working) if mask_fn is not None else None
        bonus_tok = masked_greedy_argmax(block_logits[b], mask_bonus)
        emitted.append(bonus_tok)
        bonus_emitted = True
        if bonus_tok in stops:
            stopped = True

    return BlockVerifyStep(
        emitted_tokens=tuple(emitted),
        accepted_draft_tokens=accepted,
        drafted_tokens=b,
        stopped=stopped,
        bonus_emitted=bonus_emitted,
    )


def autoregressive_masked_greedy_decode(
    verifier_fn: Callable[[Sequence[int]], Sequence[Sequence[float]]],
    config: BlockDraftConfig,
    *,
    initial_prefix: Sequence[int] | None = None,
    mask_fn: Callable[[Sequence[int]], Sequence[bool] | None] | None = None,
    stop_token_ids: Collection[int] = (),
) -> tuple[int, ...]:
    """Reference step-by-step masked greedy decoder used to verify exact parity."""
    stops: set[int] = {int(s) for s in stop_token_ids}
    stops.add(int(config.eos_id))

    working = [int(t) for t in (initial_prefix if initial_prefix is not None else (config.bos_id,))]
    generated: list[int] = []
    for _ in range(config.max_seq_len):
        logits = verifier_fn(tuple(working))
        if len(logits) < 1:
            raise ValueError("verifier_fn returned empty logits")
        mask = mask_fn(working) if mask_fn is not None else None
        tok = masked_greedy_argmax(logits[0], mask)
        generated.append(tok)
        working.append(tok)
        if tok in stops:
            break
    return tuple(generated)


def block_speculative_decode(
    drafter_fn: Callable[[Sequence[int], int], Sequence[int]],
    verifier_fn: Callable[[Sequence[int]], Sequence[Sequence[float]]],
    config: BlockDraftConfig | None = None,
    *,
    initial_prefix: Sequence[int] | None = None,
    mask_fn: Callable[[Sequence[int]], Sequence[bool] | None] | None = None,
    stop_token_ids: Collection[int] = (),
    sig_id: int | None = None,
    adaptive_controller: AdaptiveDraftController | None = None,
    motif_table: MacroPrefixMotifTable | None = None,
) -> BlockSpeculativeResult:
    """Run DFlash-style parallel block speculative decoding to completion.

    Integrates optionally with ``AdaptiveDraftController`` (dynamic lookahead ``K``)
    and ``MacroPrefixMotifTable`` (zero-cost deterministic prefix continuations).
    """
    cfg = config if config is not None else BlockDraftConfig()
    committed = [int(t) for t in (initial_prefix if initial_prefix is not None else (cfg.bos_id,))]
    generated: list[int] = []
    rounds = 0
    total_drafted = 0
    total_accepted = 0
    motif_hits = 0
    motif_accepted_total = 0
    stop_reason = "max_seq_len"

    while len(generated) < cfg.max_seq_len:
        remaining = cfg.max_seq_len - len(generated)
        target_k = (
            adaptive_controller.current_k if adaptive_controller is not None else cfg.block_size
        )
        # At most remaining - 1 draft tokens needed when remaining == 1 (1 bonus token finishes),
        # or min(target_k, remaining) otherwise; max_emit guarantees exact truncation.
        k = min(target_k, remaining)

        motif_tokens: tuple[int, ...] = ()
        if motif_table is not None and sig_id is not None and k > 0:
            motif_tokens = motif_table.suggest(sig_id, committed, max_tokens=k)
            if motif_tokens:
                motif_hits += 1

        if len(motif_tokens) >= k:
            draft = motif_tokens[:k]
        elif motif_tokens:
            tail_k = k - len(motif_tokens)
            tail = tuple(int(t) for t in drafter_fn(tuple(committed) + motif_tokens, tail_k))[
                :tail_k
            ]
            draft = motif_tokens + tail
        else:
            draft = tuple(int(t) for t in drafter_fn(tuple(committed), k))[:k]

        t0 = time.perf_counter()
        step = verify_block_greedy(
            committed,
            draft,
            verifier_fn=verifier_fn,
            mask_fn=mask_fn,
            eos_id=cfg.eos_id,
            stop_token_ids=stop_token_ids,
            max_emit=remaining,
        )
        verify_ms = (time.perf_counter() - t0) * 1000.0

        rounds += 1
        total_drafted += step.drafted_tokens
        total_accepted += step.accepted_draft_tokens
        generated.extend(step.emitted_tokens)
        committed.extend(step.emitted_tokens)

        if motif_table is not None and motif_tokens:
            m_acc = min(step.accepted_draft_tokens, len(motif_tokens))
            motif_accepted_total += m_acc
            motif_table.record_outcome(motif_tokens, m_acc)

        if adaptive_controller is not None and step.drafted_tokens > 0:
            adaptive_controller.update(
                step.accepted_draft_tokens, step.drafted_tokens, verify_ms=verify_ms
            )

        if step.stopped:
            stop_reason = "eos"
            break
        if not step.emitted_tokens:
            stop_reason = "empty_step"
            break

    accept_rate = (float(total_accepted) / float(total_drafted)) if total_drafted > 0 else 0.0
    emitted_per_round = (float(len(generated)) / float(rounds)) if rounds > 0 else 0.0
    return BlockSpeculativeResult(
        token_ids=tuple(generated),
        rounds=rounds,
        drafted_tokens=total_drafted,
        accepted_tokens=total_accepted,
        accept_rate=accept_rate,
        emitted_per_round=emitted_per_round,
        stop_reason=stop_reason,
        motif_hits=motif_hits,
        motif_accepted_tokens=motif_accepted_total,
    )
