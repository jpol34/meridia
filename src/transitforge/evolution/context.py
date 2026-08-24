from __future__ import annotations

from dataclasses import dataclass

from scipy.stats import binomtest

from transitforge.evolution.store import EvolutionStore

_DIFFICULTY_ORDER = ("easy", "moderate", "weak")
_SIGNIFICANCE_CASES = ("weak", "moderate")  # matches what drives recall_score
_RECOVERED_STATUSES = {
    "exact",
    "harmonic",
}  # matches evaluation/baseline_benchmark.py::recall_by_case


def build_champion_summary(
    champion_source: str, champion_recall_by_case: list[dict], champion_recall_score: float | None
) -> str:
    recall_lines = "\n".join(
        f"  {row['case']}: recall={row['recall']:.3f} (n={row['n']})"
        for row in champion_recall_by_case
    )
    score_str = f"{champion_recall_score:.3f}" if champion_recall_score is not None else "n/a"
    return (
        f"recall_score (mean of weak+moderate recall) = {score_str}\n"
        f"recall by case:\n{recall_lines}\n\n"
        f"source code:\n```python\n{champion_source}\n```"
    )


def weakest_case(recall_by_case: list[dict]) -> str:
    non_control = [row for row in recall_by_case if row.get("case") != "control"]
    if not non_control:
        return "no data yet"
    worst = min(non_control, key=lambda row: row["recall"])
    return f"'{worst['case']}' case, recall={worst['recall']:.3f} (n={worst['n']})"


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


@dataclass
class SignificanceResult:
    significant: bool
    p_value: float
    n_discordant: int


def paired_significance_test(
    champion_rows: list[dict], candidate_rows: list[dict], alpha: float = 0.05
) -> SignificanceResult:
    """McNemar's exact test (via scipy.stats.binomtest -- already a project dependency, so this
    needs no new one) on champion vs. candidate stage3 results, paired by (tic_id, seed, case)
    identity present on both sides. Restricted to weak+moderate cases, matching what actually
    drives recall_score -- pairing on 'easy'/'control' would test agreement on cases that don't
    gate promotion anyway.

    Only discordant pairs (one side recovered, the other didn't) carry information under
    McNemar's test; concordant pairs (both recovered or both missed) are uninformative and
    dropped, same as the standard test's definition. Zero discordant pairs means there's no
    evidence either way (not a tie, not a division error) -- reported as not significant."""
    champion_by_key = {
        (row["tic_id"], row["seed"], row["case"]): row["status"]
        for row in champion_rows
        if row.get("case") in _SIGNIFICANCE_CASES
    }
    candidate_by_key = {
        (row["tic_id"], row["seed"], row["case"]): row["status"]
        for row in candidate_rows
        if row.get("case") in _SIGNIFICANCE_CASES
    }
    shared_keys = champion_by_key.keys() & candidate_by_key.keys()

    b = 0  # champion recovered, candidate did not
    c = 0  # candidate recovered, champion did not
    for key in shared_keys:
        champion_recovered = champion_by_key[key] in _RECOVERED_STATUSES
        candidate_recovered = candidate_by_key[key] in _RECOVERED_STATUSES
        if champion_recovered and not candidate_recovered:
            b += 1
        elif candidate_recovered and not champion_recovered:
            c += 1

    n_discordant = b + c
    if n_discordant == 0:
        return SignificanceResult(significant=False, p_value=1.0, n_discordant=0)

    p_value = float(binomtest(min(b, c), n_discordant, 0.5).pvalue)
    return SignificanceResult(
        significant=bool(p_value < alpha), p_value=p_value, n_discordant=n_discordant
    )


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


def summarize_recent_candidates(store: EvolutionStore, n: int = 5) -> str:
    recent = store.get_recent_candidates(n)
    if not recent:
        return "none yet"
    lines = []
    for row in recent:
        hypothesis = (row.get("hypothesis") or "(no hypothesis)").strip().splitlines()[0][:160]
        score = row.get("last_recall_score")
        score_str = f"{score:.3f}" if score is not None else "n/a"
        lines.append(
            f"  gen {row['generation']}, candidate {row['id']}: status={row['status']} "
            f"stage={row.get('last_stage')} recall_score={score_str} -- {hypothesis}"
        )
    return "\n".join(lines)
