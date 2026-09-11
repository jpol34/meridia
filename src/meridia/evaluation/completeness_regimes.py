"""Phase 6.0.4 (docs/ROADMAP.md): the shared, dependency-free source of truth for this project's
observed-transit-count (N) completeness regimes, and for the caveat text every surface that prints
a recall/completeness/F(q) figure must attach to it.

WHY THIS MODULE EXISTS SEPARATELY FROM `real_planet_recall.py`: `real_planet_recall.py` already
owned all of these constants (and still re-exports them, so every existing import keeps working),
but importing it transitively pulls in `Archive`, `EvolutionStore`, `sandbox.runner`,
`real_planet_divergence` and `batman` -- measured at ~2.8s and ~860 modules on this project's own
environment. That is an absurd price for a Streamlit page that wants one sentence of caption text,
so the constants, the band enum, the Wilson helper and the caveat text live here, in a module whose
only import is `enum`. `real_planet_recall.py` imports FROM here; nothing here imports from it.

THE HONEST CURRENT STATE (6.0.4's central finding -- do not soften this anywhere it is surfaced):
the banding machinery below is fully built and unit-tested, but as of this writing it has **zero
usable data to fire against**. `datasets/real_planets.json` contains 100 stars; exactly two of them
(TIC 320411045 and TIC 332558858) have `n_observed_events <= 2`, both at N=2, and there are **no
true N=1 monotransits in the set at all**. Both of those two stars sit in the `sealed` block, not
`open` -- so the default `meridia real-planet-recall` invocation (open stars only) scores zero
few-event stars, `recall` is `None`, and the few-event stratum reports
`StratumBandStatus.UNDEFINED`. The ~50-60% ceiling below is therefore a *documented target this
project cannot currently measure itself against*, not a bar it has passed. It reports UNDEFINED,
which is the correct answer, and must never be read as a PASS.

The ceiling figures themselves come from docs/ROADMAP.md Phase 1.5 / Phase 6.0: "the achievable
ceiling from software/statistics alone is real completeness ~50-60% at N=1-2 (vs. Kepler's >85% at
N>=3), driven by a genuine physical degeneracy (one transit constrains depth/duration but leaves
period/eccentricity underdetermined), not just weaker statistics." Do not change these numbers
without re-reading that section."""

from __future__ import annotations

from enum import Enum

# Phase 1.5 (docs/ROADMAP.md): "the literature's own completeness ceiling for 1-2 observed
# transits at typical planet sizes is ~50-60%." 5.2-A cites this band directly -- do not change
# without re-reading that section.
FEW_EVENT_CEILING_LOW = 0.50
FEW_EVENT_CEILING_HIGH = 0.60
# Stars with n_observed_events in [1, FEW_EVENT_MAX_N] fall in the banded stratum; everything
# above is the unbanded "3+ events" stratum.
FEW_EVENT_MAX_N = 2

# Phase 6.0 (docs/ROADMAP.md): "vs. Kepler's >85% at N>=3". This is a REFERENCE point for the
# many-transit regime, deliberately NOT a band this project checks itself against -- there is no
# `MANY_EVENT_CEILING_LOW/HIGH` pair because 5.2-A explicitly declined to band the 3+ stratum.
MANY_EVENT_REFERENCE_COMPLETENESS = 0.85

FEW_EVENT_LABEL = "1-2 events"
MANY_EVENT_LABEL = "3+ events"

# z-score for a two-sided 95% Wilson interval (== scipy.stats.norm.ppf(0.975)); hardcoded rather
# than importing scipy.stats for one constant.
_WILSON_Z_95 = 1.959963984540054


class StratumBandStatus(str, Enum):
    """5.2-A's explicit status enum -- matching `evolution/champion_reeval.py::
    classify_reeval_gap`'s house style ("explicit status enum instead of silent NULL") -- for the
    few-event stratum's completeness-ceiling band."""

    PASS = "pass"
    BELOW_BAND = "below_band"  # a real gap against the literature's own ceiling
    ABOVE_BAND = "above_band_check_overfitting"  # exceeding the ceiling is suspicious, not a win
    NOT_BANDED = "not_banded"  # the 3+-event stratum: no band applies, per 5.2-A
    UNDEFINED = "undefined"  # no stars in this stratum -- recall is undefined


def wilson_interval(successes: int, n: int, z: float = _WILSON_Z_95) -> tuple[float, float] | None:
    """5.2-B: closed-form Wilson score interval for a binomial proportion `successes / n`.

    Chosen over a bootstrap or a leave-one-out/jackknife CI: the second adversarial plan review
    rejected jackknife as not producing a usable CI, and the star-level sampling unit here is a
    simple Bernoulli trial per star (recovered / not) with no correlated-rows structure the way
    `evolution/statistics.py::bootstrap_recall_ci` has to account for (that one resamples
    (tic_id, seed, case) rows and exists specifically to handle within-star correlation across
    seeds/cases) -- so a closed-form interval is both simpler and exact here, with no resampling
    loop needed. Wilson (not the normal/Wald approximation) specifically because it stays
    well-behaved at small n and at proportions near 0 or 1, both of which are realistic at this
    stratum's typical size (a handful to a few dozen stars).

    Returns None for n <= 0 (recall itself is undefined with no stars).

    CAVEAT WHEN REUSED AT ROW LEVEL (`evolution/gap_recall_impact.py::compute_benchmark_n_mix`):
    Wilson assumes i.i.d. Bernoulli trials. Benchmark *rows* are not i.i.d. -- one star contributes
    up to 24 rows (8 injection seeds x 3 case tiers) sharing that star's own photometry -- so a
    row-level Wilson interval is anti-conservative there and is labelled as such at every point it
    is printed. It is kept anyway as a cheap scale-of-noise indicator, exactly as
    `compute_gap_recall_impact` keeps `bootstrap_ci_baseline` as a cross-check rather than a claim.

    Raises ValueError if `successes`/`n` are not integers (roadmap 6.0.8 guard): `phat = successes
    / n` and the variance terms below silently understate variance for a non-integer `k`/`n` (a
    proportion computed from a real-valued count, e.g. a coverage-weighted sum, is not what this
    binomial formula models), so this is a fail-fast check rather than a silent miscalibration.
    `bool` is rejected too (a `bool` is an `int` subclass in Python but is never a meaningful count
    here).
    """
    if isinstance(successes, bool) or isinstance(n, bool):
        raise ValueError(f"successes/n must be plain integers, got bool: {successes!r}, {n!r}")
    if not isinstance(successes, int) or not isinstance(n, int):
        raise ValueError(
            f"successes/n must be integers (non-integer k/n silently understates Wilson's "
            f"variance) -- got successes={successes!r} ({type(successes).__name__}), "
            f"n={n!r} ({type(n).__name__})"
        )
    if n <= 0:
        return None
    phat = successes / n
    denom = 1.0 + z**2 / n
    center = (phat + z**2 / (2 * n)) / denom
    margin = (z / denom) * ((phat * (1 - phat) / n + z**2 / (4 * n**2)) ** 0.5)
    return max(0.0, center - margin), min(1.0, center + margin)


def stratum_label_for(n_observed_events: int | float) -> str:
    """Widened from `int` to `int | float` (roadmap 6.0.8): `gap_recall_impact.py`'s N-mix report
    now buckets on `N_eff` (a continuous coverage-weighted effective transit count), not a raw
    epoch count, and this is the shared source of truth both callers bucket against. The
    comparison itself (`<=`) is unchanged and works identically for either type."""
    return FEW_EVENT_LABEL if n_observed_events <= FEW_EVENT_MAX_N else MANY_EVENT_LABEL


def regime_caveat_text(n_observed_events: int | None) -> str:
    """One paragraph naming which completeness regime a SPECIFIC figure sits in, per 6.0.4's
    "anywhere this project surfaces a confidence/completeness figure for a few-transit candidate
    should say what regime it's in."

    `None` means the observed-transit count is unknown for this figure (the common case for an
    aggregate, and for any per-candidate F(q), which is averaged across many stars/cases/seeds
    spanning a range of N and therefore has no single principled N -- see 6.0.4's explicit
    non-goal of adding an N column to `archive`/`candidate_metrics`).

    Every percentage is formatted from the constants above, never re-typed as a literal, so the
    text cannot drift away from (or inflate past) the band the code actually checks."""
    few = f"~{FEW_EVENT_CEILING_LOW:.0%}-{FEW_EVENT_CEILING_HIGH:.0%}"
    many = f">{MANY_EVENT_REFERENCE_COMPLETENESS:.0%}"
    many_min_n = FEW_EVENT_MAX_N + 1
    if n_observed_events is None:
        return (
            "N-regime UNKNOWN for this figure: it is not attributable to a single observed-transit "
            f"count, so neither the few-transit ceiling ({few} completeness at N<="
            f"{FEW_EVENT_MAX_N}) nor the many-transit reference ({many} at N>="
            f"{many_min_n}) can be claimed for it. Treat it as uncalibrated against either "
            "regime until N is known."
        )
    if n_observed_events <= FEW_EVENT_MAX_N:
        return (
            f"FEW-TRANSIT regime (N={n_observed_events} observed transit(s), <= {FEW_EVENT_MAX_N}): "
            f"the achievable completeness ceiling from photometry/statistics alone is {few}, NOT "
            f"the many-transit {many} figure. A missed detection here is expected at that rate and "
            "is not by itself evidence of a weak detector."
        )
    return (
        f"MANY-TRANSIT regime (N={n_observed_events} observed transits, >= {many_min_n}): the "
        f"{few} few-transit ceiling does not apply; this is the regime the {many} many-transit "
        "reference describes."
    )


# One-sentence form for dashboard captions -- pages that show a benchmark-wide recall/F(q) figure
# with no N attached at all. Deliberately short: the long form belongs in CLI output and README.
BENCHMARK_REGIME_CAVEAT_SHORT = (
    f"N-regime caveat (roadmap 6.0.4): this is a benchmark-wide aggregate over stars with MIXED "
    f"observed-transit counts, not a calibrated few-transit completeness estimate -- at "
    f"N<={FEW_EVENT_MAX_N} the achievable ceiling is ~{FEW_EVENT_CEILING_LOW:.0%}-"
    f"{FEW_EVENT_CEILING_HIGH:.0%} vs. >{MANY_EVENT_REFERENCE_COMPLETENESS:.0%} at "
    f"N>={FEW_EVENT_MAX_N + 1}; run `meridia benchmark-n-mix` for this benchmark's own N mix."
)

# Longer form for CLI output. Includes the honest current-state finding, per 6.0.4's requirement
# that it be surfaced rather than buried.
BENCHMARK_REGIME_CAVEAT = (
    "N-REGIME CAVEAT (docs/ROADMAP.md 6.0.4): the recall/F(q) figures above are benchmark-wide "
    "aggregates over stars with a MIXED number of observed transits. They are NOT a calibrated "
    "few-transit completeness estimate, and they must not be read against a Kepler-parity number. "
    f"On ~27-day single-sector TESS baselines with a 0.5-15 day period search, many injected cases "
    f"yield only 1-2 observed transits, where the achievable completeness ceiling from photometry "
    f"and statistics alone is ~{FEW_EVENT_CEILING_LOW:.0%}-{FEW_EVENT_CEILING_HIGH:.0%} -- vs. "
    f">{MANY_EVENT_REFERENCE_COMPLETENESS:.0%} at N>={FEW_EVENT_MAX_N + 1}.\n"
    "  Run `meridia benchmark-n-mix` for this benchmark's own N<=2 vs N>=3 population mix and "
    "per-bucket recovery rate.\n"
    "  `meridia real-planet-recall` reports the banded few-transit stratum -- but note that the "
    "real-planet set's OPEN stars currently contain ZERO stars with N<=2 (the only two such stars "
    "in the whole 100-star set are N=2 and both sealed; there are no N=1 monotransits at all), so "
    "that band currently reports UNDEFINED, not PASS. This project has no measured few-transit "
    "completeness number yet."
)
