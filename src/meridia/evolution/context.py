from __future__ import annotations

_DIFFICULTY_ORDER = ("easy", "moderate", "weak")
_RECOVERED_STATUSES = {
    "exact",
    "harmonic",
}  # matches evaluation/baseline_benchmark.py::recall_by_case


def recall_delta_vs_baseline(
    candidate_recall_by_case: list[dict], baseline_recall_by_case: list[dict]
) -> dict[str, float]:
    """Per-case recall delta (candidate - baseline) for cases present in both. Diagnostic only --
    never fed into promotion/scoring logic, so it can't distort the experiment or get overfit to
    any specific candidate's implementation; it just automates a comparison that was otherwise
    being done by hand, by re-running the baseline benchmark and diffing manually, every time."""
    baseline_by_case = {row["case"]: row["recall"] for row in baseline_recall_by_case}
    return {
        row["case"]: row["recall"] - baseline_by_case[row["case"]]
        for row in candidate_recall_by_case
        if row["case"] in baseline_by_case
    }


def format_recall_delta(deltas: dict[str, float]) -> str:
    parts = []
    for case in _DIFFICULTY_ORDER:
        if case in deltas:
            pct = deltas[case] * 100.0
            sign = "+" if pct >= 0 else ""
            parts.append(f"{case} {sign}{pct:.1f}pp")
    return ", ".join(parts) if parts else "n/a"


def monotonicity_warning(recall_by_case: list[dict]) -> str | None:
    """Difficulty tiers should never get easier as they get harder -- easy recall should be >=
    moderate recall should be >= weak recall. A violation is a general, method-agnostic red flag
    that something is likely wrong in candidate selection/ranking logic specifically (not just
    "the signal is hard"), independent of what the candidate's code actually does -- this is what
    surfaced the bug in an early live candidate (easy recall lower than moderate) without needing
    to read its source."""
    by_case = {
        row["case"]: row["recall"] for row in recall_by_case if row["case"] in _DIFFICULTY_ORDER
    }
    ordered = [by_case[c] for c in _DIFFICULTY_ORDER if c in by_case]
    for earlier, later in zip(ordered, ordered[1:], strict=False):
        if later > earlier + 1e-9:
            pairs = ", ".join(f"{c}={by_case[c]:.3f}" for c in _DIFFICULTY_ORDER if c in by_case)
            return f"non-monotonic recall by difficulty ({pairs})"
    return None


def false_positive_rate(stage3_raw_rows: list[dict]) -> float | None:
    """Fraction of stage3 control-case rows (no injected transit) where the detector's top score
    is at or above this SAME row set's own recovery floor -- the lowest top_score among its
    genuinely recovered (status in _RECOVERED_STATUSES) injected (weak/moderate/easy) rows.

    Relative rather than existence-based ("top_score is not None"): BLSDetector.detect() (and any
    BLS-derived candidate) always returns its top-N periodogram peaks with no significance gate,
    so an existence check on control rows reads ~100% forever regardless of detector quality --
    there's no natural zero to compare against without an arbitrary absolute threshold. Comparing
    each control top_score against this row set's own demonstrated "this score corresponds to a
    real detection" floor gives a parameter-free, detector-relative baseline instead.

    Returns None if there are no control rows, OR if this row set never recovered an injected case
    (floor undefined) -- a candidate that never demonstrates a genuine detection has no basis for
    comparison; treat this as "undefined," not "0% FPR." Used both for display AND, since PR #43
    (2026-08-24), as a promotion gate: evolution/loop.py's promotion block blocks a challenger
    from becoming champion if this regresses beyond SelectionConfig.fpr_regression_tolerance
    (archive.py) past the current champion's FPR -- see RESEARCH_LOG.md for the original
    display-only decision and its later supersession."""
    control_rows = [row for row in stage3_raw_rows if row.get("case") == "control"]
    if not control_rows:
        return None

    recovery_floor_scores = [
        row["top_score"]
        for row in stage3_raw_rows
        if row.get("case") != "control"
        and row.get("status") in _RECOVERED_STATUSES
        and row.get("top_score") is not None
    ]
    if not recovery_floor_scores:
        return None
    floor = min(recovery_floor_scores)

    n_false_positive = sum(
        1 for row in control_rows if row.get("top_score") is not None and row["top_score"] >= floor
    )
    return n_false_positive / len(control_rows)
