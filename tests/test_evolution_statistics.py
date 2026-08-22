from __future__ import annotations

from transitforge.evolution.statistics import bootstrap_recall_ci


def _rows(star_statuses: dict) -> list[dict]:
    """star_statuses: {tic_id: [status, status, ...]} -- one row per status entry, all tagged
    "weak" case (case label doesn't matter to recall_by_case beyond grouping)."""
    rows = []
    for tic_id, statuses in star_statuses.items():
        for i, status in enumerate(statuses):
            rows.append(
                {
                    "tic_id": tic_id,
                    "seed": i,
                    "case": "weak",
                    "true_period_days": 3.0,
                    "status": status,
                }
            )
    return rows


def test_bootstrap_ci_none_with_fewer_than_two_stars():
    rows = _rows({"v0": ["exact", "exact"]})
    assert bootstrap_recall_ci(rows, n_resamples=100, seed=0) is None


def test_bootstrap_ci_none_on_empty_rows():
    assert bootstrap_recall_ci([], n_resamples=100, seed=0) is None


def test_bootstrap_ci_deterministic_given_fixed_seed():
    rows = _rows(
        {
            "v0": ["exact", "exact", "not_recovered"],
            "v1": ["not_recovered", "not_recovered", "exact"],
            "v2": ["exact", "not_recovered", "not_recovered"],
        }
    )
    ci_a = bootstrap_recall_ci(rows, n_resamples=500, seed=42)
    ci_b = bootstrap_recall_ci(rows, n_resamples=500, seed=42)
    assert ci_a == ci_b


def test_bootstrap_ci_exact_on_fully_uniform_case():
    """When every star has identical recall (all exact), every possible resample -- with
    replacement, any composition -- must score exactly 1.0, so the CI collapses to a point."""
    rows = _rows({f"v{i}": ["exact"] * 4 for i in range(6)})
    ci = bootstrap_recall_ci(rows, n_resamples=200, seed=1)
    assert ci is not None
    lower, upper = ci
    assert lower == 1.0
    assert upper == 1.0


def test_bootstrap_ci_widens_with_fewer_stars():
    """More independent stars -> resample composition averages out -> tighter CI. Each star is
    fully "good" (all exact) or fully "bad" (all not_recovered), so which stars a resample draws
    genuinely changes the aggregate recall -- unlike a per-star 50/50 mix, where every resample
    scores identically regardless of composition and the CI trivially collapses to a point."""
    small = _rows({"v0": ["exact"] * 4, "v1": ["not_recovered"] * 4})
    large = _rows(
        {f"v{i}": (["exact"] * 4 if i % 2 == 0 else ["not_recovered"] * 4) for i in range(20)}
    )

    small_ci = bootstrap_recall_ci(small, n_resamples=2000, seed=7)
    large_ci = bootstrap_recall_ci(large, n_resamples=2000, seed=7)

    assert small_ci is not None and large_ci is not None
    small_width = small_ci[1] - small_ci[0]
    large_width = large_ci[1] - large_ci[0]
    assert large_width < small_width
