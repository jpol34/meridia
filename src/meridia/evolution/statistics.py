from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from meridia.evaluation.baseline_benchmark import recall_by_case
from meridia.evolution.fitness import REAL_FAR_CASE_LABEL, fitness
from meridia.evolution.funnel import recall_score_from_recall_by_case


def bootstrap_recall_ci(
    rows: list[dict],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float] | None:
    """(1-alpha) percentile bootstrap CI for recall_score, resampling over unique `tic_id`s --
    NOT over individual (tic_id, seed, case) rows. Stars are the independent sampling unit: a
    star contributes multiple correlated rows (several seeds x several cases), and resampling
    those rows directly would be pseudo-replication, understating the true CI width. Each
    resample draws `n_stars` tic_ids with replacement, keeps every row belonging to each drawn
    star (so a star drawn twice contributes all its rows twice), and recomputes
    `recall_score_from_recall_by_case` on the resampled set -- reusing the exact same scoring
    definition used everywhere else, not a duplicated one.

    Returns None if there are fewer than 2 unique stars (no meaningful resampling possible)."""
    if not rows:
        return None

    df = pd.DataFrame(rows)
    tic_ids = df["tic_id"].unique()
    if len(tic_ids) < 2:
        return None

    rng = np.random.default_rng(seed)
    by_star = {tic_id: group for tic_id, group in df.groupby("tic_id", sort=False)}

    scores = []
    for _ in range(n_resamples):
        drawn = rng.choice(tic_ids, size=len(tic_ids), replace=True)
        resampled = pd.concat([by_star[tic_id] for tic_id in drawn], ignore_index=True)
        scores.append(recall_score_from_recall_by_case(recall_by_case(resampled)))

    lower = float(np.percentile(scores, 100 * (alpha / 2)))
    upper = float(np.percentile(scores, 100 * (1 - alpha / 2)))
    return lower, upper


@dataclass
class PairedBootstrapResult:
    delta_observed: float  # F_a(q) - F_b(q) on the full data
    p_value: float  # two-sided, (count+1)/(B+1)-smoothed -- never exactly 0
    ci_lower: float
    ci_upper: float
    n_stars: int
    n_resamples: int
    n_discordant: int  # min(n_le, n_ge) -- the smaller tail count the p-value is built from


def paired_bootstrap_delta(
    rows_a: list[dict],
    rows_b: list[dict],
    q: float,
    seed: int,
    n_resamples: int = 4000,
    alpha: float = 0.05,
    require_real_far: bool = False,
) -> PairedBootstrapResult | None:
    """Paired star-level bootstrap for the difference in threshold-matched fitness,
    ΔF = F_a(q) - F_b(q), between two candidates evaluated on the same stars.

    Same resampling unit as bootstrap_recall_ci -- unique tic_ids, drawn with replacement, PAIRED
    (each drawn star contributes its rows to BOTH candidates in that resample), because the star
    is the exchangeable unit: seeds and cases within a star are correlated (same photometry, same
    sampled base period), so item-level pairing (the old McNemar's implicit assumption) pretends
    far more independent information than exists.

    Preregistered details (see the plan): tau_q is RECOMPUTED inside each resample from the
    resampled stars' own control rows -- threshold uncertainty enters the variance honestly; the
    resulting discreteness at small star counts is accepted and disclosed. The two-sided p-value
    uses (count+1)/(n_resamples+1) smoothing so it is never exactly 0 at finite B.

    Phase 2.4 (B4a): mid-p tie correction. A resampled delta landing EXACTLY at 0.0 (a real,
    non-negligible occurrence at this project's small star counts and coarse threshold-matched
    recall, which only takes values on a small discrete grid) previously counted toward BOTH
    `n_le` and `n_ge` -- the standard exact-test convention, but one that makes the two-sided
    p-value systematically conservative (inflated) whenever ties are common, because every tied
    resample inflates whichever tail ends up smaller. The mid-p correction instead splits each
    tie 0.5/0.5 between the two tails (the standard fix for this exact defect in small-sample
    paired/sign tests) -- a resample at 0 contributes half a count to `n_le` and half to `n_ge`
    rather than a full count to both. This is provably less conservative than the uncorrected
    version whenever ties occur (see `tests/test_evolution_statistics.py`'s hand-constructed
    tied-sample case) and identical to it whenever they don't.

    Only stars present in BOTH candidates' rows participate (paired comparison). Returns None if
    fewer than 2 shared stars, or if F(q) is undefined for either candidate on the shared stars
    (no control rows)."""
    if not rows_a or not rows_b:
        return None

    # Phase 5.5-F: each candidate's rows are PARTITIONED into a resampled block and a fixed
    # block before anything else happens.
    #
    #   resampled = INJECTED + CONTROL rows, keyed by tic_id exactly as before
    #   fixed     = REAL_FAR rows, passed through untouched on every resample
    #
    # Three independent reasons the real_far rows must not join the star resample:
    #
    # 1. **They are not the same exchangeable unit.** real_far rows come from DEV stars; the
    #    injected/control rows come from VALIDATION stars. Pooling them would silently take
    #    `n_stars` from 46 to 66, corrupting both the gate's own bookkeeping and the MEANING of
    #    "resample a star" -- the bootstrap would be mixing two different populations as if one.
    # 2. **real_far is deliberately a FIXED quantity within a run** (a constant K-star DEV draw,
    #    see funnel.real_far_stars). Resampling it would inject variance into the gate's CI that
    #    corresponds to no real uncertainty the gate is entitled to average over.
    # 3. **It makes `far_penalty` a provably constant scalar per candidate across all resamples**,
    #    because the real_far rows are byte-identical in every resample. That is exactly the
    #    desired semantics: the gate feels the ordinary recall bootstrap distribution SCALED by
    #    each candidate's fixed penalty, rather than the penalty itself being (mis-)resampled.
    #    `tests/test_evolution_statistics.py` asserts both halves of this -- n_stars == 46, and
    #    the returned delta distribution equalling the recall-only one scaled by the two fixed
    #    penalties.
    #
    # `fitness()` itself stays a pure function of whatever full row set it is handed (so the
    # archive, k-NN novelty, the prompt and this gate all read one number); the partitioning is
    # this function's responsibility alone.
    by_star_a: dict = {}
    by_star_b: dict = {}
    fixed_a: list[dict] = []
    fixed_b: list[dict] = []
    for row in rows_a:
        if row.get("case") == REAL_FAR_CASE_LABEL:
            fixed_a.append(row)
        else:
            by_star_a.setdefault(row["tic_id"], []).append(row)
    for row in rows_b:
        if row.get("case") == REAL_FAR_CASE_LABEL:
            fixed_b.append(row)
        else:
            by_star_b.setdefault(row["tic_id"], []).append(row)

    # `shared` -- and therefore `n_stars` -- is built from the RESAMPLED block only.
    shared = sorted(set(by_star_a) & set(by_star_b))
    if len(shared) < 2:
        return None

    def _delta(star_ids) -> float | None:
        pooled_a = [row for tic_id in star_ids for row in by_star_a[tic_id]] + fixed_a
        pooled_b = [row for tic_id in star_ids for row in by_star_b[tic_id]] + fixed_b
        f_a = fitness(pooled_a, q, require_real_far=require_real_far)
        f_b = fitness(pooled_b, q, require_real_far=require_real_far)
        if f_a is None or f_b is None:
            return None
        return f_a - f_b

    delta_observed = _delta(shared)
    if delta_observed is None:
        return None

    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_resamples):
        drawn = rng.choice(shared, size=len(shared), replace=True)
        delta = _delta(drawn)
        # A resample where F(q) is undefined (possible only if some star has no control rows and
        # the draw happened to pick only such stars) is scored as no-difference rather than
        # silently dropped -- dropping would bias the tail counts toward significance.
        deltas.append(0.0 if delta is None else delta)

    deltas_arr = np.asarray(deltas)
    n_lt = int(np.sum(deltas_arr < 0.0))
    n_gt = int(np.sum(deltas_arr > 0.0))
    n_eq = int(np.sum(deltas_arr == 0.0))
    # Mid-p: each exact tie contributes half a count to EACH tail instead of a full count to
    # BOTH (the uncorrected/conservative convention) -- see this function's docstring. `n_le`/
    # `n_ge` below are therefore floats, not counts of resamples; `n_discordant` (below) rounds
    # for a human-readable integer, matching what promotion_attempts.n_discordant already stores.
    n_le = n_lt + 0.5 * n_eq
    n_ge = n_gt + 0.5 * n_eq
    p_value = min(1.0, 2.0 * (min(n_le, n_ge) + 1) / (n_resamples + 1))

    return PairedBootstrapResult(
        delta_observed=float(delta_observed),
        p_value=float(p_value),
        ci_lower=float(np.percentile(deltas_arr, 100 * (alpha / 2))),
        ci_upper=float(np.percentile(deltas_arr, 100 * (1 - alpha / 2))),
        n_stars=len(shared),
        n_resamples=n_resamples,
        n_discordant=round(min(n_le, n_ge)),
    )


def holm_reject(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """Holm step-down correction: sort ascending, compare p_(i) against alpha/(m-i), stop at the
    first non-rejection (everything after it is also not rejected). Controls the familywise
    error rate at alpha for the whole family -- here, all of a generation's challengers tested
    against the champion, which is what the old procedure (test only the argmax, uncorrected)
    silently failed to do. Returns rejections in the input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    rejected = [False] * m
    for rank, idx in enumerate(order):
        if p_values[idx] <= alpha / (m - rank):
            rejected[idx] = True
        else:
            break
    return rejected
