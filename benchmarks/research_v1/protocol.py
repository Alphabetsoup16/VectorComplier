"""Core protocol, allowlist sanitization, manifest integrity, and statistics for `research_v1`."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROTOCOL_DIR = Path(__file__).resolve().parent
PROTOCOL_MANIFEST_PATH = PROTOCOL_DIR / "protocol_manifest.json"

REQUIRED_PREDICTION_FIELDS = (
    "run_id",
    "request_id",
    "attempt_index",
    "seed",
    "checkpoint_id",
    "checkpoint_sha256",
    "actual_backend",
    "route",
    "route_reason",
    "signature_source",
    "args_source",
    "program_ir_sha256",
    "wasm_sha256",
    "validation_status",
    "trap_reason",
    "fuel_used",
    "selected_candidate_index",
    "result_provenance",
    "raw_wasm_output",
    "final_response",
    "used_fallback",
    "stage_timings_ms",
    "failure_reason",
    "terminal_outcome",
)


def load_protocol_manifest() -> dict[str, Any]:
    return dict(json.loads(PROTOCOL_MANIFEST_PATH.read_text(encoding="utf-8")))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return sha256_bytes(raw)


def sanitize_generator_request(
    row: Mapping[str, Any],
    manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and enforce the strict allowlisted generator input schema.

    Fails closed if any forbidden scorer-only key is present anywhere in `row`.
    """
    m = manifest if manifest is not None else load_protocol_manifest()
    forbidden = set(m["forbidden_generator_fields"])
    present_forbidden = forbidden.intersection(row.keys())
    if present_forbidden:
        raise ValueError(
            f"Generator input contains forbidden scorer-only key(s): {sorted(present_forbidden)}"
        )

    track = str(row.get("track") or "prompt_only")
    tracks = m["tracks"]
    if track not in tracks:
        raise ValueError(f"Unsupported track {track!r}; expected one of {sorted(tracks.keys())}")
    allowed = set(tracks[track]["allowlisted_fields"])
    extra = set(row.keys()) - allowed
    if extra:
        raise ValueError(
            f"Generator input for track {track!r} contains non-allowlisted key(s): {sorted(extra)}"
        )
    req_id = str(row.get("request_id") or "").strip()
    prompt = str(row.get("prompt") or "")
    if not req_id or not prompt.strip():
        raise ValueError("Generator input requires non-empty `request_id` and `prompt`.")

    out: dict[str, Any] = {"request_id": req_id, "prompt": prompt, "track": track}
    if "signature" in row and "signature" in allowed:
        out["signature"] = row["signature"]
    if "public_examples" in row and "public_examples" in allowed:
        out["public_examples"] = row["public_examples"]
    return out


def validate_prediction_row(
    row: Mapping[str, Any],
    manifest: Mapping[str, Any] | None = None,
) -> None:
    m = manifest if manifest is not None else load_protocol_manifest()
    missing = [k for k in REQUIRED_PREDICTION_FIELDS if k not in row]
    if missing:
        raise ValueError(f"Prediction row missing required fields: {missing}")
    valid_outcomes = set(m["terminal_outcomes"])
    outcome = str(row["terminal_outcome"])
    if outcome not in valid_outcomes:
        raise ValueError(f"Invalid terminal_outcome {outcome!r}; expected one of {valid_outcomes}")
    if not isinstance(row["stage_timings_ms"], Mapping):
        raise ValueError("Prediction row `stage_timings_ms` must be a mapping.")


def git_head_sha(repo_root: Path | None = None) -> str:
    cwd = repo_root or PROTOCOL_DIR.parent.parent
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return "unknown"


def collect_environment_metadata() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def write_prediction_manifest(
    out_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    run_id: str,
    seed: int,
    input_path: Path,
    checkpoint_id: str,
    checkpoint_sha256: str,
    actual_backend: str,
    command: Sequence[str],
    extra_meta: Mapping[str, Any] | None = None,
) -> Path:
    manifest = load_protocol_manifest()
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    meta_path = out_dir / "run_meta.json"

    lines: list[str] = []
    for row in rows:
        validate_prediction_row(row, manifest)
        lines.append(json.dumps(dict(row), sort_keys=True, ensure_ascii=True))
    pred_bytes = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    pred_path.write_bytes(pred_bytes)

    meta: dict[str, Any] = {
        "protocol_version": manifest["protocol_version"],
        "run_id": run_id,
        "seed": int(seed),
        "git_sha": git_head_sha(),
        "input_sha256": sha256_file(input_path),
        "predictions_sha256": sha256_bytes(pred_bytes),
        "num_rows": len(rows),
        "checkpoint_id": checkpoint_id,
        "checkpoint_sha256": checkpoint_sha256,
        "actual_backend": actual_backend,
        "environment": collect_environment_metadata(),
        "command": list(command),
    }
    if extra_meta:
        meta["extra"] = dict(extra_meta)
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta_path


def verify_and_load_predictions(pred_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta_path = pred_dir / "run_meta.json"
    pred_path = pred_dir / "predictions.jsonl"
    if not meta_path.is_file() or not pred_path.is_file():
        raise FileNotFoundError(
            f"Incomplete prediction directory {pred_dir}: expected run_meta.json and predictions.jsonl"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    actual_sha = sha256_file(pred_path)
    expected_sha = str(meta.get("predictions_sha256") or "")
    if actual_sha != expected_sha:
        raise ValueError(
            f"Prediction manifest digest mismatch (tampered or corrupted): "
            f"expected {expected_sha}, got {actual_sha}"
        )
    manifest = load_protocol_manifest()
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(pred_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in predictions.jsonl line {lineno}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object on predictions.jsonl line {lineno}")
        validate_prediction_row(obj, manifest)
        rows.append(obj)
    if len(rows) != int(meta.get("num_rows", -1)):
        raise ValueError(f"Row count mismatch: meta={meta.get('num_rows')}, actual={len(rows)}")
    return dict(meta), rows


def family_clustered_bootstrap_ci(
    items: Sequence[tuple[str, float]],
    *,
    n_resamples: int = 2000,
    seed: int = 11,
) -> dict[str, float]:
    """Compute point estimate and family-clustered 95% percentile bootstrap CI."""
    if not items:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n_items": 0.0, "n_families": 0.0}
    by_fam: dict[str, list[float]] = {}
    for fam, val in items:
        by_fam.setdefault(str(fam), []).append(float(val))
    fams = sorted(by_fam.keys())
    point = sum(v for _, v in items) / len(items)
    macro = sum(sum(by_fam[f]) / len(by_fam[f]) for f in fams) / len(fams)

    rng = random.Random(seed)
    boot_micro: list[float] = []
    boot_macro: list[float] = []
    k = len(fams)
    for _ in range(n_resamples):
        chosen = [fams[rng.randrange(k)] for _ in range(k)]
        vals: list[float] = []
        fam_means: list[float] = []
        for f in chosen:
            fv = by_fam[f]
            vals.extend(fv)
            fam_means.append(sum(fv) / len(fv))
        boot_micro.append(sum(vals) / len(vals))
        boot_macro.append(sum(fam_means) / len(fam_means))
    boot_micro.sort()
    boot_macro.sort()
    lo_idx = max(0, int(0.025 * n_resamples))
    hi_idx = min(n_resamples - 1, int(0.975 * n_resamples))
    return {
        "micro_mean": round(point, 6),
        "micro_ci95_low": round(boot_micro[lo_idx], 6),
        "micro_ci95_high": round(boot_micro[hi_idx], 6),
        "macro_mean": round(macro, 6),
        "macro_ci95_low": round(boot_macro[lo_idx], 6),
        "macro_ci95_high": round(boot_macro[hi_idx], 6),
        "n_items": float(len(items)),
        "n_families": float(k),
    }


def paired_mcnemar_exact_p(b_wins: int, c_wins: int) -> float:
    """Two-sided exact binomial (McNemar) p-value on discordant pairs (b, c)."""
    n = b_wins + c_wins
    if n == 0:
        return 1.0
    k = min(b_wins, c_wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def paired_latency_ratio_ci(
    baseline_ms: Sequence[float],
    candidate_ms: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 11,
) -> dict[str, float]:
    """Paired bootstrap 95% CI on median(baseline) / median(candidate)."""
    if len(baseline_ms) != len(candidate_ms) or not baseline_ms:
        return {"ratio": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}

    def _med(xs: Sequence[float]) -> float:
        s = sorted(xs)
        n = len(s)
        return s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])

    n = len(baseline_ms)
    denom = _med(candidate_ms)
    point = (_med(baseline_ms) / denom) if denom > 0 else 0.0
    rng = random.Random(seed)
    ratios: list[float] = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        bm = _med([baseline_ms[i] for i in idxs])
        cm = _med([candidate_ms[i] for i in idxs])
        ratios.append((bm / cm) if cm > 0 else 0.0)
    ratios.sort()
    return {
        "ratio": round(point, 4),
        "ci95_low": round(ratios[max(0, int(0.025 * n_resamples))], 4),
        "ci95_high": round(ratios[min(n_resamples - 1, int(0.975 * n_resamples))], 4),
    }
