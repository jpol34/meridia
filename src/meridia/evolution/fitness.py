"""Threshold-matched fitness F(q) and behavioral signatures over stage3 raw rows.

Every function here is a pure function of its inputs -- no RNG, no wall clock, no I/O -- so the
selection layer built on top of them is replayable bit-for-bit from the SQLite store. Rows are
the `stage3_raw_rows` dict shape persisted by loop.py: keys tic_id, seed, case, status,
top_score (see funnel.py::_run_stage).

Why F(q) exists: the legacy `recall_score` counts a row recovered whenever the top-ranked
candidate's period matches ground truth, with NO score threshold -- so a detector that always
returns its best guess "detects" everything it can, and nothing in selection rewards score
contrast between real signals and signal-free curves (the axis on which TLS-style improvements
actually live). Historical note: the pre-fix legacy `false_positive_rate` (context.py) measured
~100% for every candidate regardless of detector quality, an existence-check definition bug fixed
before this module was created -- today's legacy FPR is a real, meaningful, per-candidate-varying
number (see context.py::false_positive_rate's docstring), it just isn't gated on. F(q) exists for
a different reason than "legacy FPR is broken": it thresholds each candidate's detections at the
(1-q) quantile of its OWN control-case score distribution -- the Hippke & Heller (2019)
matched-FPR protocol -- so recall is only claimed at a controlled false-alarm rate RELATIVE TO
THAT CANDIDATE, resisting the specific gaming vector of a candidate that inflates recall by
scoring everything highly, which legacy FPR's recovery-floor definition does not resist the same
way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Statuses that count as a recovery, matching context.py::paired_significance_test's set.
_RECOVERED_STATUSES = ("exact", "harmonic")
# The cases fitness (and signatures) are computed over -- same pair recall_score uses.
FITNESS_CASES = ("weak", "moderate")
# Cases surfaced in thresholded_recall_by_case's output beyond FITNESS_CASES, for display only
# (archive.py/prompts.py). "easy" is deliberately excluded from FITNESS_CASES/fitness()/the
# signature universe (that's unchanged), but the raw recall number is real and was previously
# only computed transiently in loop.py for the monotonicity-warning log line, never archived or
# shown to the LLM -- so a genuine "recall gets worse as difficulty gets easier" bug was
# invisible to the model even though the archive digest already had room to show it.
DISPLAY_CASES = FITNESS_CASES + ("easy",)
CONTROL_CASE = "control"


def control_scores(rows: list[dict]) -> list[float]:
    """Control-case top_scores, with a null top_score mapped to -inf: an empty candidate list on
    a signal-free curve is a *correct* non-detection and must count as an arbitrarily low score,
    not be silently dropped (dropping it would bias the threshold upward)."""
    return [
        float(row["top_score"]) if row["top_score"] is not None else -math.inf
        for row in rows
        if row["case"] == CONTROL_CASE
    ]


def matched_fpr_threshold(rows: list[dict], q: float) -> float | None:
    """tau_q = the (1-q) quantile of this candidate's own control-score distribution, using the
    "higher" interpolation (deterministic, conservative: the realized control false-alarm rate is
    <= q, never above it). Returns None when there are no control rows at all -- fitness is then
    undefined rather than silently unthresholded."""
    scores = control_scores(rows)
    if not scores:
        return None
    return float(np.quantile(np.asarray(scores, dtype=float), 1.0 - q, method="higher"))


def _row_recovered(row: dict, tau: float) -> bool:
    return (
        row["status"] in _RECOVERED_STATUSES
        and row["top_score"] is not None
        and float(row["top_score"]) >= tau
    )


def thresholded_recall_by_case(rows: list[dict], q: float) -> dict[str, dict] | None:
    """Per-case recall counting a row recovered only if its status matches AND its top_score
    clears tau_q. Returns {case: {"n": int, "recall": float}} for DISPLAY_CASES (fitness cases
    plus "easy", for visibility -- see DISPLAY_CASES), or None when tau_q is undefined (no
    control rows)."""
    tau = matched_fpr_threshold(rows, q)
    if tau is None:
        return None

    out: dict[str, dict] = {}
    for case in DISPLAY_CASES:
        case_rows = [row for row in rows if row["case"] == case]
        if not case_rows:
            continue
        recovered = sum(1 for row in case_rows if _row_recovered(row, tau))
        out[case] = {"n": len(case_rows), "recall": recovered / len(case_rows)}
    return out


def fitness(rows: list[dict], q: float) -> float | None:
    """F(q) = mean of the thresholded weak and moderate recalls -- the same case weighting as
    the legacy recall_score, so trajectories stay comparable across the metric change. None when
    undefined (no control rows, or no weak/moderate rows). Only averages FITNESS_CASES entries --
    thresholded_recall_by_case's output may also carry "easy" (DISPLAY_CASES), which must never
    feed fitness/selection, just the prompt/archive display."""
    by_case = thresholded_recall_by_case(rows, q)
    if not by_case:
        return None
    scores = [by_case[case]["recall"] for case in FITNESS_CASES if case in by_case]
    if not scores:
        return None
    return sum(scores) / len(scores)


ItemKey = tuple[str, int, str]  # (tic_id, seed, case)


def item_universe_from_rows(row_sets: list[list[dict]]) -> list[ItemKey]:
    """The canonical, sorted list of (tic_id, seed, case) items a signature is computed over --
    the union across all supplied row sets, restricted to the fitness cases. Sorting fixes bit
    order, so signatures are only comparable between candidates sharing the same universe;
    callers scope universes by (manifest_hash, funnel_config_hash, seed) and must never mix
    scopes -- seed is part of the universe's identity too, since stage3's injection realizations
    (and thus the `seed` component of every ItemKey) are derived from the ambient run seed."""
    items: set[ItemKey] = set()
    for rows in row_sets:
        for row in rows:
            if row["case"] in FITNESS_CASES:
                items.add((str(row["tic_id"]), int(row["seed"]), str(row["case"])))
    return sorted(items)


def behavioral_signature(rows: list[dict], tau: float, universe: list[ItemKey]) -> str:
    """Hex-encoded bit-vector of thresholded recovery outcomes over `universe`, one bit per item
    in sorted order (FunSearch's behavioral signature, with thresholded recovery as the score
    function). An item the candidate has no row for scores 0 -- consistent with the funnel's
    "crash = not recovered". Bits are packed MSB-first into bytes; a universe not divisible by 8
    is zero-padded at the end, which is harmless because equal-length universes pad identically."""
    outcome: dict[ItemKey, bool] = {}
    for row in rows:
        if row["case"] in FITNESS_CASES:
            key = (str(row["tic_id"]), int(row["seed"]), str(row["case"]))
            outcome[key] = _row_recovered(row, tau)

    bits = [outcome.get(item, False) for item in universe]
    packed = bytearray((len(bits) + 7) // 8)
    for i, bit in enumerate(bits):
        if bit:
            packed[i // 8] |= 1 << (7 - (i % 8))
    return packed.hex()


def signature_bits(signature: str, n_items: int) -> list[bool]:
    """Decode a hex signature back to its per-item bits (inverse of behavioral_signature's
    packing; trailing pad bits beyond n_items are dropped)."""
    raw = bytes.fromhex(signature)
    return [bool(raw[i // 8] & (1 << (7 - (i % 8)))) for i in range(n_items)]


def unique_failures(
    signature: str, best_signature: str, universe: list[ItemKey], limit: int = 5
) -> list[ItemKey]:
    """Items the best archive cluster recovers that this signature does not -- the sharpest
    'where you are behind' feedback for prompt building (replaces the old one-line
    weakest_case)."""
    bits = signature_bits(signature, len(universe))
    best_bits = signature_bits(best_signature, len(universe))
    return [
        item for item, b, best in zip(universe, bits, best_bits, strict=False) if best and not b
    ][:limit]


def hamming_distance(sig_a: str, sig_b: str) -> int:
    """Bit-level Hamming distance between two same-universe signatures (diagnostic only -- cluster
    identity is exact equality; see the plan's signature-fragmentation risk for the pre-agreed
    fallback that would make distance load-bearing)."""
    if len(sig_a) != len(sig_b):
        raise ValueError("signatures from different item universes are not comparable")
    return sum(bin(int(a, 16) ^ int(b, 16)).count("1") for a, b in zip(sig_a, sig_b, strict=False))


@dataclass
class ScoredRows:
    """One candidate's full stage3 scoring under F(q) -- computed once, consumed by both the
    archive layer and the dashboard."""

    q: float
    threshold: float | None
    fitness: float | None
    recall_by_case: dict[str, dict] | None
    signature: str | None


def score_rows(rows: list[dict], q: float, universe: list[ItemKey]) -> ScoredRows:
    tau = matched_fpr_threshold(rows, q)
    if tau is None:
        return ScoredRows(q, None, None, None, None)
    return ScoredRows(
        q=q,
        threshold=tau,
        fitness=fitness(rows, q),
        recall_by_case=thresholded_recall_by_case(rows, q),
        signature=behavioral_signature(rows, tau, universe),
    )
