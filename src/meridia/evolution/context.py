from __future__ import annotations

_DIFFICULTY_ORDER = ("easy", "moderate", "weak")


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
