"""Versioned lossless Stitch motif codec bridging `decomposer` and `adaptive_spec` (Move 1/2).

Pure-stdlib module (zero numpy/torch/mlx imports) that mines, persists, compresses,
expands, and converts frequent Macro-IR motifs into a `MacroPrefixMotifTable` for
zero-cost deterministic speculative draft continuations.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adaptive_spec import MacroPrefixMotifTable

CODEC_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class CodecMotif:
    """Lossless contiguous Macro-IR token motif with assigned non-colliding ID."""

    macro_id: int
    name: str
    tokens: tuple[str, ...]
    token_ids: tuple[int, ...]
    count: int
    tokens_saved: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "macro_id": self.macro_id,
            "name": self.name,
            "tokens": list(self.tokens),
            "token_ids": list(self.token_ids),
            "length": len(self.tokens),
            "count": self.count,
            "tokens_saved": self.tokens_saved,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CodecMotif:
        return cls(
            macro_id=int(data["macro_id"]),
            name=str(data["name"]),
            tokens=tuple(str(t) for t in data["tokens"]),
            token_ids=tuple(int(i) for i in data["token_ids"]),
            count=int(data.get("count", 0)),
            tokens_saved=int(data.get("tokens_saved", 0)),
        )


class StitchMotifCodec:
    """Versioned Stitch-style Macro-IR motif compressor with guaranteed lossless round-trip."""

    def __init__(
        self,
        motifs: Sequence[CodecMotif],
        *,
        base_vocab_size: int = 160,
        source: str = "unspecified",
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.base_vocab_size = int(base_vocab_size)
        self.source = str(source)
        self.metadata = dict(metadata or {})
        self.motifs: tuple[CodecMotif, ...] = tuple(motifs)
        self._by_id: dict[int, CodecMotif] = {m.macro_id: m for m in self.motifs}
        self._by_name: dict[str, CodecMotif] = {m.name: m for m in self.motifs}
        if len(self._by_id) != len(self.motifs):
            raise ValueError("Duplicate macro_id detected in StitchMotifCodec")
        for m in self.motifs:
            if m.macro_id < self.base_vocab_size:
                raise ValueError(
                    f"Motif {m.name!r} macro_id={m.macro_id} collides with base_vocab_size={self.base_vocab_size}"
                )

    @property
    def extended_vocab_size(self) -> int:
        if not self.motifs:
            return self.base_vocab_size
        return max(m.macro_id for m in self.motifs) + 1

    @classmethod
    def mine_from_id_sequences(
        cls,
        sequences: Sequence[Sequence[int]],
        vocab_names: Sequence[str],
        *,
        num_motifs: int = 16,
        min_len: int = 3,
        max_len: int = 8,
        min_count: int = 15,
        source: str = "train_only",
        metadata: Mapping[str, Any] | None = None,
    ) -> StitchMotifCodec:
        """Mine `num_motifs` non-overlapping lossless motifs directly from training token-ID lists."""
        base_v = len(vocab_names)
        working: list[list[int]] = [
            [int(t) for t in seq] for seq in sequences if len(seq) >= min_len
        ]
        motifs: list[CodecMotif] = []

        for k in range(max(0, int(num_motifs))):
            counts: dict[tuple[int, ...], int] = {}
            for seq in working:
                s_len = len(seq)
                for ln in range(min_len, min(max_len, s_len) + 1):
                    for i in range(0, s_len - ln + 1):
                        gram = tuple(seq[i : i + ln])
                        # Skip padding/BOS tokens (0/1)
                        if 0 in gram or 1 in gram:
                            continue
                        counts[gram] = counts.get(gram, 0) + 1
            best_gram: tuple[int, ...] | None = None
            best_gain = 0
            for gram, cnt in counts.items():
                if cnt < min_count:
                    continue
                gain = cnt * (len(gram) - 1)
                if gain > best_gain:
                    best_gain = gain
                    best_gram = gram
            if best_gram is None or best_gain <= 0:
                break

            macro_id = base_v + k
            g_len = len(best_gram)
            new_working: list[list[int]] = []
            actual_hits = 0
            for seq in working:
                out: list[int] = []
                i = 0
                while i < len(seq):
                    if i + g_len <= len(seq) and tuple(seq[i : i + g_len]) == best_gram:
                        out.append(macro_id)
                        i += g_len
                        actual_hits += 1
                    else:
                        out.append(seq[i])
                        i += 1
                new_working.append(out)
            working = new_working

            # Store expanded base tokens so expand_ids works in a single deterministic pass
            expanded_ids: list[int] = []
            by_prev = {m.macro_id: m.token_ids for m in motifs}
            for tid in best_gram:
                if tid in by_prev:
                    expanded_ids.extend(by_prev[tid])
                else:
                    expanded_ids.append(tid)
            tok_names = tuple(
                vocab_names[tid] if 0 <= tid < base_v else f"tok_{tid}" for tid in expanded_ids
            )
            motifs.append(
                CodecMotif(
                    macro_id=macro_id,
                    name=f"stitch_motif_{k:02d}",
                    tokens=tok_names,
                    token_ids=tuple(expanded_ids),
                    count=actual_hits,
                    tokens_saved=actual_hits * (g_len - 1),
                )
            )
        return cls(motifs, base_vocab_size=base_v, source=source, metadata=metadata)

    def compress_ids(self, ids: Sequence[int]) -> list[int]:
        """Greedily replace motif spans with `macro_id`s (longest motif match preferred)."""
        cur = [int(t) for t in ids]
        # Apply in longest-expanded-first order so composite motifs compress cleanly.
        for m in sorted(self.motifs, key=lambda x: (-len(x.token_ids), x.macro_id)):
            g = m.token_ids
            glen = len(g)
            if glen == 0 or len(cur) < glen:
                continue
            nxt: list[int] = []
            i = 0
            while i < len(cur):
                if i + glen <= len(cur) and tuple(cur[i : i + glen]) == g:
                    nxt.append(m.macro_id)
                    i += glen
                else:
                    nxt.append(cur[i])
                    i += 1
            cur = nxt
        return cur

    def expand_ids(self, ids: Sequence[int]) -> list[int]:
        """Losslessly expand all `macro_id`s back into base Macro-IR token IDs."""
        cur = [int(t) for t in ids]
        for _ in range(len(self.motifs) + 1):
            changed = False
            nxt: list[int] = []
            for tid in cur:
                m = self._by_id.get(tid)
                if m is not None:
                    nxt.extend(m.token_ids)
                    changed = True
                else:
                    nxt.append(tid)
            cur = nxt
            if not changed:
                break
        return cur

    def compression_stats(self, sequences: Sequence[Sequence[int]]) -> dict[str, Any]:
        raw_total = 0
        comp_total = 0
        roundtrip_ok = 0
        for seq in sequences:
            orig = [int(t) for t in seq]
            comp = self.compress_ids(orig)
            exp = self.expand_ids(comp)
            raw_total += len(orig)
            comp_total += len(comp)
            if exp == orig:
                roundtrip_ok += 1
        saved = raw_total - comp_total
        return {
            "programs": len(sequences),
            "roundtrip_ok": roundtrip_ok,
            "roundtrip_lossless": roundtrip_ok == len(sequences),
            "raw_tokens": raw_total,
            "compressed_tokens": comp_total,
            "tokens_saved": saved,
            "savings_pct": round(100.0 * saved / max(1, raw_total), 2),
            "compression_ratio_x": round(raw_total / max(1, comp_total), 3),
        }

    def to_prefix_motif_table(
        self,
        *,
        sig_ids: Sequence[int] = (0, 1, 2, 3, 4),
        min_prefix: int = 2,
        max_prefix: int = 5,
        min_count: int = 1,
        min_confidence: float = 0.5,
    ) -> MacroPrefixMotifTable:
        """Export mined motif continuations into a `MacroPrefixMotifTable` for speculative decoding."""
        table = MacroPrefixMotifTable(
            min_prefix_len=min_prefix,
            max_prefix_len=max_prefix,
            min_count=min_count,
            min_confidence=min_confidence,
        )
        for m in self.motifs:
            seq = m.token_ids
            if len(seq) <= min_prefix:
                continue
            for sid in sig_ids:
                table.ingest(int(sid), seq)
        return table

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": CODEC_SCHEMA_VERSION,
            "base_vocab_size": self.base_vocab_size,
            "extended_vocab_size": self.extended_vocab_size,
            "source": self.source,
            "metadata": self.metadata,
            "motifs": [m.to_dict() for m in self.motifs],
        }

    def save(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return dest

    @classmethod
    def load(cls, path: str | Path) -> StitchMotifCodec:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            [CodecMotif.from_dict(item) for item in raw.get("motifs", [])],
            base_vocab_size=int(raw.get("base_vocab_size", 160)),
            source=str(raw.get("source", "loaded")),
            metadata=raw.get("metadata") or {},
        )
