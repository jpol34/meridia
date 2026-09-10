"""Threshold-matched fitness F(q) and behavioral signatures over stage3 raw rows.

Every function here is a pure function of its inputs -- no RNG, no wall clock, no I/O -- so the
selection layer built on top of them is replayable bit-for-bit from the SQLite store. Rows are
the `stage3_raw_rows` dict shape persisted by loop.py: keys tic_id, seed, case, status,
top_score (see funnel.py::_run_stage).

Why F(q) exists: the legacy `recall_score` counts a row recovered whenever the top-ranked
candidate's period matches ground truth, with NO score threshold -- so a detector that always
returns its best guess "detects" everything it can, and nothing in selection rewards score
contrast between real signals and signal-free curves (the axis on which TLS-style improvements
actually live). F(q) thresholds each candidate's detections against its OWN control-case score
distribution, at the smallest observed control score whose strict exceedance rate is <= q (see
`matched_fpr_threshold`) -- the Hippke & Heller (2019) matched-FPR protocol -- so recall
is only claimed at a controlled false-alarm rate RELATIVE TO THAT CANDIDATE, resisting the
specific gaming vector of a candidate that inflates recall by scoring everything highly.

Historical note: this module previously coexisted with a `false_positive_rate` metric
(context.py, since removed) defined as "fraction of controls scoring at or above the single
weakest recovered true positive" -- a min-statistic with almost no discriminating power (reads
~99.5% for nearly any method without a hard significance gate). It was used for both display and,
since PR #43, as the actual promotion gate. `partial_auc` (below) replaces it as the gate metric:
normalized partial AUC over FPR in [0, q], integrated from the same control/injection score
distributions -- higher is better (opposite polarity from the old FPR), and it uses the full ROC
curve rather than a single order statistic. See RESEARCH_LOG.md for the full rationale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

# Statuses that count as a recovery, matching context.py::_RECOVERED_STATUSES.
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
# Phase 5.5-F. Spelled as a literal rather than imported from evaluation/benchmark.py's
# REAL_FAR_CASE on purpose: this module is deliberately dependency-free (pure functions over row
# dicts, no evaluation-layer imports) so it stays replayable straight from the SQLite store.
# `tests/test_fitness.py` pins this string to `REAL_FAR_CASE.label` so the two cannot drift.
REAL_FAR_CASE_LABEL = "real_far"

# The real-noise false-alarm rate at which `far_penalty` reaches zero. Calibrated, not guessed:
# an offline replay of the archived stage3 candidates against this exact real_far battery measured
# the `far_real` distribution BEFORE any of this wiring was written, and the cap was chosen against
# it under Phase 5.5-F's preregistered rule on `z` (the fraction of currently-scoring candidates
# driven to F'=0). Measured z = 0.247 at n=75 (0.32 at n=30, 0.26 at n=63), identical under both
# threshold conventions.
#
# The full evidence is preserved in `docs/notes/real_far_calibration/` and is IRREPRODUCIBLE: it
# was measured against the pre-5.5-C archive, which has since been wiped. Re-deriving this constant
# means re-running the replay against whatever population then exists, not recovering these numbers.
FAR_CAP = 0.50


def control_scores(rows: list[dict]) -> list[float]:
    """Control-case top_scores, with a null top_score mapped to -inf: an empty candidate list on
    a signal-free curve is a *correct* non-detection and must count as an arbitrarily low score,
    not be silently dropped (dropping it would bias the threshold upward)."""
    return [
        float(row["top_score"]) if row["top_score"] is not None else -math.inf
        for row in rows
        if row["case"] == CONTROL_CASE
    ]


def control_score_summary(rows: list[dict]) -> dict | None:
    """Human-readable summary of a candidate's control-case score distribution, for display in
    the program block (llm/prompts.py::build_program_block's `control_score_summary` param) --
    NOT used in any fitness/gate computation, which is `control_scores`/`partial_auc`/
    `matched_fpr_threshold` directly.

    `control_scores` maps a null top_score (no candidate returned on a signal-free curve) to
    -inf, a correct non-detection -- but -inf is meaningless in a median/p90/max and would
    silently drag them to -inf if included (docs/phase1_plan_review.md section C). Those three
    stats are therefore computed over the FINITE scores only; the -inf rows are counted
    separately as `n_no_candidate` so that information isn't just dropped. `n` is the total
    control-row count (finite + no-candidate), matching what the rendered line's `n=` means.

    Returns None when there are no control rows at all (nothing to summarize). Returns
    median/p90/max = None (with `n_no_candidate` == `n`) when every control row was a
    no-candidate -inf -- there is no finite distribution to summarize, but the count is still
    reported."""
    scores = control_scores(rows)
    if not scores:
        return None
    finite = [s for s in scores if math.isfinite(s)]
    n_no_candidate = len(scores) - len(finite)
    if not finite:
        return {
            "n": len(scores),
            "median": None,
            "p90": None,
            "max": None,
            "n_no_candidate": n_no_candidate,
        }
    arr = np.asarray(finite, dtype=float)
    return {
        "n": len(scores),
        "median": float(np.median(arr)),
        "p90": float(np.quantile(arr, 0.9)),
        "max": float(arr.max()),
        "n_no_candidate": n_no_candidate,
    }


def partial_auc(stage3_raw_rows: list[dict], q: float) -> float | None:
    """Normalized partial AUC over FPR in [0, q] -- the score-contrast metric that replaces the
    legacy `context.py::false_positive_rate` (removed in Phase 0.1 of docs/ROADMAP.md). Legacy FPR
    was a min-statistic (fraction of controls at/above the single weakest recovered true-positive
    score) with almost no discriminating power -- every method read ~99%+ regardless of quality.
    pAUC(q) instead measures how well a candidate separates recovered-injection scores from
    control scores specifically in the low-false-alarm regime [0, q], the same regime F(q)
    thresholds at (same `q` -- SelectionConfig.q).

    Negatives = control-case rows (reuses `control_scores`: a null top_score maps to -inf, a
    correct non-detection). Positives = every non-control row, scored `top_score` if genuinely
    recovered (status in _RECOVERED_STATUSES and top_score not None) else -inf -- a wrong-period
    detection or a miss is exactly as bad as no detection at all for this metric, at every
    threshold. "easy" rows count as positives here (unlike F(q)/FITNESS_CASES, which is
    weak+moderate only) so pAUC stays a genuinely different, independent axis from F(q) rather
    than a redundant re-derivation of it.

    Computed directly in numpy rather than via sklearn.metrics.roc_curve, which rejects -inf
    inputs: thresholds are the unique observed scores across both classes in descending order;
    at each threshold, FPR(t) = mean(negatives >= t), TPR(t) = mean(positives >= t); (0, 0) is
    prepended (the operating point above every threshold, where nothing is flagged); the ROC
    curve is trapezoid-integrated over FPR in [0, q] with linear interpolation of TPR at the
    FPR = q boundary, then divided by q to normalize to [0, 1] (1.0 = perfect separation up to
    the operating point; a random classifier's ROC is the diagonal TPR=FPR, whose area under
    [0, q] is q^2/2, normalized by q -> q/2 -- the chance-level floor).

    Returns None only when there are no control rows or no non-control (injected) rows at all --
    the metric is structurally undefined, not just badly-scored. Returns 0.0 (not None) when
    controls exist but genuinely nothing was ever recovered -- deliberately different from legacy
    FPR's behavior (which returned None here, making the promotion gate unable to fire on exactly
    the worst-scoring candidates): a candidate that recovers nothing has demonstrably zero
    signal-detection capability, which is a real, comparable, worst-possible pAUC, not an
    undefined one."""
    negatives = control_scores(stage3_raw_rows)
    if not negatives:
        return None

    # Positives are selected by an explicit ALLOWLIST (`DISPLAY_CASES` = weak/moderate/easy --
    # exactly what this docstring above already claims), not by "anything that is not the control
    # case". The old `!= CONTROL_CASE` formulation was correct only because the injected cases
    # were the sole non-control rows that existed; the moment any other non-injected case appears
    # in the same row set -- Phase 5.5-F's `real_far` rows are the first -- a negation would
    # silently enrol real-noise rows as ROC positives, i.e. score a false alarm as a true
    # detection and corrupt pAUC (the promotion gate's own metric) without failing anything.
    # This is a strict no-op on every row set that exists today; see
    # `tests/test_fitness.py::test_partial_auc_positive_allowlist_is_a_no_op_on_current_cases`.
    positive_rows = [row for row in stage3_raw_rows if row.get("case") in DISPLAY_CASES]
    if not positive_rows:
        return None

    positives = [
        float(row["top_score"])
        if row.get("status") in _RECOVERED_STATUSES and row.get("top_score") is not None
        else -math.inf
        for row in positive_rows
    ]

    neg = np.asarray(negatives, dtype=float)
    pos = np.asarray(positives, dtype=float)

    thresholds = np.unique(np.concatenate([neg, pos]))[::-1]  # descending, includes -inf if present
    fpr = np.array([np.mean(neg >= t) for t in thresholds])
    tpr = np.array([np.mean(pos >= t) for t in thresholds])
    # Prepend the (0, 0) origin -- the operating point above the highest threshold, where nothing
    # (neither class) is flagged.
    fpr = np.concatenate([[0.0], fpr])
    tpr = np.concatenate([[0.0], tpr])

    # Trapezoid-integrate TPR(FPR) over FPR in [0, q], linearly interpolating TPR at the FPR = q
    # boundary if it falls strictly between two observed points.
    mask = fpr <= q
    fpr_in = fpr[mask]
    tpr_in = tpr[mask]
    if fpr_in[-1] < q:
        idx = int(
            mask.sum()
        )  # first point with fpr > q, guaranteed to exist since fpr's max is 1.0
        f0, f1 = fpr[idx - 1], fpr[idx]
        t0, t1 = tpr[idx - 1], tpr[idx]
        frac = (q - f0) / (f1 - f0) if f1 > f0 else 0.0
        tpr_at_q = t0 + frac * (t1 - t0)
        fpr_in = np.concatenate([fpr_in, [q]])
        tpr_in = np.concatenate([tpr_in, [tpr_at_q]])

    area = float(np.trapezoid(tpr_in, fpr_in))
    return area / q


def matched_fpr_threshold(rows: list[dict], q: float) -> float | None:
    """tau_q = the SMALLEST observed control score `v` such that `mean(s > v for s in controls)`
    is `<= q`. Detections are counted with a STRICT comparison (`score > tau_q`, see
    `_row_recovered`), so this construction makes the realized control false-alarm rate `<= q`
    *by construction* rather than by a quantile approximation.

    Why not a quantile. This used to be `np.quantile(controls, 1 - q, method="higher")` paired
    with a non-strict `score >= tau`, described as "conservative: the realized false-alarm rate is
    <= q". That claim was false whenever the control distribution carries a tied point-mass at the
    selected quantile: `>=` admits the ENTIRE tied mass as "detections", so a detector that
    degrades to a constant fallback score on real/signal-free data reads a realized FAR of ~1.0
    while nominally being thresholded at q. That is not hypothetical -- it is exactly how
    candidate 245 was promoted with `scr_variant_far == 1.000` (docs/ROADMAP.md Phase 5.5). The
    tie is the whole failure mode, so the fix has to be stated in terms of the realized rate, not
    an interpolation rule.

    Algorithm (O(n log n), one sort -- no scan over unique values). Sort the `n` control scores
    DESCENDING and take `tau = sorted_desc[k]` where `k = floor(q * n)` (clamped to `n - 1`):
      * at most `k` scores are strictly greater than `sorted_desc[k]` (only the entries ahead of
        it can be, and entries tied with it never are), so `mean(s > tau) <= k / n <= q`; and
      * for any observed `v < sorted_desc[k]`, at least `k + 1` scores are strictly greater, and
        `k + 1 > q * n`, so no smaller observed value satisfies the bound.
    `k = floor(q * n)` is computed in floating point; if the product rounds down across an
    integer boundary the chosen `k` is one lower than ideal, which only ever makes `tau` larger,
    i.e. errs on the conservative side of the bound. `v = max(controls)` always satisfies the
    condition (`mean(s > max) == 0`), so a valid threshold always exists.

    What is and is not guaranteed. The bound is EXACT on the control set it was fit to: for the
    returned tau, `mean(s > tau for s in control_scores(rows)) <= q` holds identically, for any
    distribution shape including a fully-tied one. It is NOT a statistical promise about held-out
    data -- a fresh draw of controls from the same detector can realize a higher false-alarm rate,
    and no finite-sample threshold can rule that out. It is also not a claim about the injected
    rows, which are scored against this same tau but play no part in deriving it.

    Edge cases. No control rows at all -> None (fitness undefined, never silently unthresholded).
    A single control row -> tau is that row's score (k = 0), so its realized FAR is 0. All
    controls tied -> tau is the tied value and NOTHING at that value counts as a detection (the
    degenerate case above, now scoring 0 recall instead of 1.0). `control_scores` maps a null
    top_score to -inf (a correct non-detection), which participates normally; if every control is
    -inf then tau is -inf and any finite score clears it, while the -inf controls themselves do
    not (`-inf > -inf` is False), so the bound still holds. NaN control scores (never produced by
    `control_scores` itself, which only maps None -> -inf and otherwise takes the row's float, but
    reachable if a detector emits a NaN top_score) are treated as +inf: an unusable score is
    counted as an exceedance rather than silently ordered arbitrarily by the sort, which biases
    tau upward -- conservative, and loud if a detector starts emitting NaNs."""
    scores = control_scores(rows)
    if not scores:
        return None
    arr = np.asarray(scores, dtype=float)
    # NaN -> +inf: conservative, and keeps the sort total (NaN has no order).
    arr = np.where(np.isnan(arr), np.inf, arr)
    n = arr.size
    k = min(int(math.floor(q * n)), n - 1)
    if k < 0:  # q < 0 is nonsense input; fall back to the strictest possible threshold.
        k = 0
    desc = np.sort(arr)[::-1]
    return float(desc[k])


def _clears_tau(score: float, tau: float) -> bool:
    """THE single definition of "this score clears the matched-FPR threshold".

    Extracted (Phase 5.5-F) so `_row_recovered` and `real_far_rate` cannot drift apart. They
    measure opposite things -- a true detection versus a false alarm -- from the same threshold,
    so if one used `>=` and the other `>`, a score sitting exactly ON tau would be counted as
    both a recovery and not-an-alarm (or neither), and the real-noise penalty would stop being
    the honest complement of the recall it multiplies. That tie is not a hypothetical: a tied
    point-mass at tau is the precise shape of the candidate-245 degeneracy (docs/ROADMAP.md
    Phase 5.5).

    Phase 5.5-A2 (PR #99) changed the matched-FPR bound from a quantile to an exact construction
    and flipped this comparison from `>=` to a strict `>`; this is that one line, and
    `real_far_rate` follows automatically since it shares this helper."""
    return score > tau


def _row_recovered(row: dict, tau: float) -> bool:
    """A row counts as a detection only on a STRICT `top_score > tau`. Strictness is load-bearing,
    not stylistic: with `>=`, a control-score point-mass sitting exactly at tau (the degenerate
    constant-fallback failure mode in docs/ROADMAP.md Phase 5.5) would be admitted wholesale and
    the realized false-alarm rate `matched_fpr_threshold` constructs would not hold."""
    return (
        row["status"] in _RECOVERED_STATUSES
        and row["top_score"] is not None
        and _clears_tau(float(row["top_score"]), tau)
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


def recall_fitness(rows: list[dict], q: float) -> float | None:
    """`f_recall(q)` -- the mean of the thresholded weak and moderate recalls. This is what
    `fitness()` was in its entirety before Phase 5.5-F; it is now one of two factors, kept as its
    own named function so the recall component stays separately computable, persistable and
    displayable (a `far_penalty` zero must be distinguishable from a "found nothing" zero).

    None when undefined (no control rows, or no weak/moderate rows). Only averages FITNESS_CASES
    entries -- thresholded_recall_by_case's output may also carry "easy" (DISPLAY_CASES), which
    must never feed fitness/selection, just the prompt/archive display."""
    by_case = thresholded_recall_by_case(rows, q)
    if not by_case:
        return None
    scores = [by_case[case]["recall"] for case in FITNESS_CASES if case in by_case]
    if not scores:
        return None
    return sum(scores) / len(scores)


def real_far_rate(rows: list[dict], q: float) -> float | None:
    """`far_real` -- the fraction of this candidate's REAL_FAR rows that raise an alarm against
    its OWN control-derived `tau`. None when the candidate has no real_far rows at all.

    A row is an alarm when it CLEARS tau under the same comparator `_row_recovered` uses (via the
    shared `_clears_tau` helper, so the two can never disagree -- notably if the matched-FPR bound
    changes from `>=` to a strict `>`), OR when it CRASHED.

    Crashed rows counting as alarms is deliberate and load-bearing. Inverted flux is `2.0 - flux`,
    i.e. values above 1.0 (evaluation/reliability_transforms.py) -- a plausible trip for a
    detector written assuming normalized dips. A detector that crashes on real inverted flux has
    FAILED on real data, which is exactly what this axis measures; treating a crash as "no data"
    would hand the worst offenders the smallest penalty. They count in the numerator AND the
    denominator, so an all-crashed candidate reads `far_real == 1.0`.

    Note the asymmetry with `control_scores`, and why it is correct: there, a null top_score maps
    to -inf because a non-detection on a signal-free curve is a CORRECT outcome that must not bias
    tau upward. Here a null top_score from a NON-crashed row is likewise no alarm (it simply never
    clears tau); only an actual crash is scored as failure."""
    tau = matched_fpr_threshold(rows, q)
    if tau is None:
        return None
    real_far_rows = [row for row in rows if row.get("case") == REAL_FAR_CASE_LABEL]
    if not real_far_rows:
        return None
    alarms = sum(
        1
        for row in real_far_rows
        if row.get("crashed", False)
        or (row.get("top_score") is not None and _clears_tau(float(row["top_score"]), tau))
    )
    return alarms / len(real_far_rows)


def far_penalty(far_real: float, q: float, far_cap: float = FAR_CAP) -> float:
    """The multiplicative real-noise generalization penalty:
    `clip((far_cap - far_real) / (far_cap - q), 0, 1)`.

    Shape, and why each piece is what it is:

    * **Flat at 1.0 for `far_real <= q`.** Deliberate, NOT an oversight to be smoothed later. `q`
      is the protocol's declared operating point; a candidate whose held-out real-noise FAR is at
      or under it has met the bar. Rewarding further improvement BELOW `q` would create pressure
      to keep raising `tau` and trade recall away for a false-alarm rate nobody asked for -- the
      timid-detector pathology. (At K=20 stars x 2 realizations the `far_real` grid is 0.025-wide
      anyway, far too coarse for a sub-`q` ramp to resolve anything real.)
    * **Linear ramp from 1.0 down to 0.0 across `far_real` in [q, far_cap].** Graded, so the
      search feels a gradient rather than a cliff it can only fall off.
    * **Hard 0.0 at/above `far_cap`.** An absorbing floor: at that point the detector is firing on
      real noise more often than not, and no amount of synthetic recall should buy it a promotion.

    MULTIPLICATIVE, not an additive bonus, and that choice is what keeps the degenerate case
    absorbing. Under the matched-FPR tau, a constant-score candidate (the candidate-245 failure
    mode) scores `far_real = 0` AND `f_recall = 0` -- nothing clears its own threshold. An
    additive "low FAR" bonus would therefore hand the single worst detector in the archive a
    positive score for free, re-rewarding the exact pathology the exact-bound fix removes. A
    product leaves it at 0."""
    if far_cap <= q:  # nonsense configuration; degenerate to a pure pass/fail at the cap.
        return 1.0 if far_real <= q else 0.0
    return float(min(1.0, max(0.0, (far_cap - far_real) / (far_cap - q))))


def fitness(
    rows: list[dict],
    q: float,
    far_cap: float = FAR_CAP,
    require_real_far: bool = False,
) -> float | None:
    """F'(q) = `f_recall(q) * far_penalty(far_real)` -- Phase 5.5-F.

    Before this, `fitness()` measured synthetic-injection recall ONLY, and real-world false-alarm
    behavior was checked once at the very end of a run with zero feedback into selection. That is
    how a champion with a 100% real-data false-alarm rate got promoted (docs/ROADMAP.md Phase
    5.5). Folding the real-noise term in HERE -- into the one function that drives selection every
    generation -- is the fix: the search itself is now pressured away from high-real-FAR
    candidates instead of discovering the problem after the fact.

    To be precise about what was and was not missing, because the framing matters for anyone
    changing this later: stage3's `control` case is NOT synthetic. It is real, never-injected
    VALIDATION flux, and `matched_fpr_threshold` already derives `tau` from it, which already
    creates real selection gradient (score real noise highly and your own threshold rises,
    costing you recall). What was missing is GENERALIZATION pressure -- nothing checked whether a
    `tau` fitted to that in-sample pool still holds on real noise the candidate was never
    thresholded against. Do not reintroduce any "control rows carry no gradient" claim here; it
    is false.

    This stays a PURE function of its full row set, so archive score, k-NN novelty, the prompt
    display and the promotion gate all read the same number. `statistics.py::
    paired_bootstrap_delta` is responsible for not resampling the real_far rows -- see its
    docstring; that partitioning lives there, not here.

    Undefined-value policy, two disjoint cases, deliberately different:
      * **No real_far rows at all** -> None. The sub-stage never completed (budget exhaustion, or
        crash-fraction rejection of the whole sub-stage), so the axis was not measured. Matches
        `matched_fpr_threshold`'s existing precedent of returning None for missing control rows:
        an unmeasured quantity is undefined, not zero.
      * **Real_far rows exist but every one crashed** -> `far_real = 1.0` -> `F' = 0`. Measured
        and failed, so penalized rather than dropped. This is the common case this item exists to
        catch.
    `require_real_far` is what separates those two branches, and it has to be a caller-supplied
    flag rather than something inferred from the rows: "no real_far rows" is ALSO what a run with
    the axis switched off looks like, and those two situations must not score the same. The live
    stage3 path passes `require_real_far=funnel_config.real_far_enabled`, so a candidate that was
    supposed to have real_far rows and doesn't scores None (undefined -- not silently unpenalized,
    which would be the 5.5-F-shaped bug all over again). Everything else -- earlier stages, the
    baseline/trusted-detector paths, and every pre-5.5-F test -- leaves it False and keeps exactly
    the old behavior, `F' == f_recall`."""
    f_recall = recall_fitness(rows, q)
    if f_recall is None:
        return None
    far_real = real_far_rate(rows, q)
    if far_real is None:
        return None if require_real_far else f_recall
    return f_recall * far_penalty(far_real, q, far_cap)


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
    # Phase 5.5-F: the factors behind `fitness`, carried alongside the product so every consumer
    # (store persistence, ArchiveEntry, analyze-run, the digest note) can tell a reliability zero
    # apart from a capability zero. All None when the real_far axis produced no rows.
    f_recall: float | None = None
    far_real: float | None = None
    far_penalty: float | None = None


def score_rows(
    rows: list[dict],
    q: float,
    universe: list[ItemKey],
    far_cap: float = FAR_CAP,
    require_real_far: bool = False,
) -> ScoredRows:
    tau = matched_fpr_threshold(rows, q)
    if tau is None:
        return ScoredRows(q, None, None, None, None)
    far = real_far_rate(rows, q)
    return ScoredRows(
        q=q,
        threshold=tau,
        fitness=fitness(rows, q, far_cap=far_cap, require_real_far=require_real_far),
        recall_by_case=thresholded_recall_by_case(rows, q),
        signature=behavioral_signature(rows, tau, universe),
        f_recall=recall_fitness(rows, q),
        far_real=far,
        far_penalty=None if far is None else far_penalty(far, q, far_cap),
    )


# --- Phase 1.1: concrete per-example misses ----------------------------------------------------
#
# MissKind deliberately has FOUR members, not five: docs/phase1_plan_draft.md's original draft
# proposed a fifth kind, "harmonic_alias", for a recovered_period_days that lands near a small
# rational multiple (m/n) of true_period_days but which classify_recovery (evaluation/recovery.py)
# did NOT accept as a harmonic (n outside [2, max_harmonic=4], or outside the 3% tolerance).
# docs/phase1_plan_review.md section C (adopted, see phase1_plan_draft.md's "Judgment calls
# resolved") dropped that as a distinct class: the 3% tolerance and m,n<=6 bound are arbitrary and
# add test surface for no decision the LLM would make differently. A harmonic-ratio miss is
# therefore classified as plain "wrong_period" -- but ConcreteMiss.period_ratio still carries the
# ratio, so a 1.5x/2x pattern is visible in the rendered line even without a separate label.
MissKind = Literal["crashed", "no_candidate", "below_own_threshold", "wrong_period"]


@dataclass(frozen=True)
class ConcreteMiss:
    """One row this candidate missed (or found-but-didn't-trust), for prompt display
    (llm/prompts.py::build_program_block's `concrete_misses` param) -- the "specific cases this
    program misses" table (docs/phase1_plan_draft.md section 1.1).

    `nominal_depth_ppm` is deliberately named "nominal", NOT "depth_ppm": it is
    `(injected_rp_rs ** 2) * 1e6`, the depth a purely equatorial (b=0) transit of that Rp/Rs would
    have -- NOT the actual observed/geometric depth. docs/phase1_plan_review.md section A.6: Phase
    0.3 diversified injections to sample impact parameter b in [0, 1] INCLUDING grazing transits
    (injection/sampling.py), so a grazing weak injection's true observed depth is shallower than
    `(Rp/Rs)^2` -- sometimes much shallower. The stage3 row dict does not carry
    `inclination_deg`/`a_rs`/`duration_days` needed to compute a real geometric depth (funnel.py
    drops them from the row even though `EvaluationEvent` has them), and the review's judgment
    call (given this PR's scope/risk) is to label the field honestly as nominal rather than take on
    the schema-shape risk of threading those fields through both the live-write and
    resume-reconstruction row-append sites. This also means the "shallowest first" depth ordering
    within a miss-kind (see `concrete_misses`) is a NOMINAL-depth ordering, which is fine as long
    as it's labeled -- which it is, both here and in the rendered prompt text."""

    tic_id: str
    seed: int
    case: str
    kind: MissKind
    nominal_depth_ppm: float | None
    true_period_days: float | None
    recovered_period_days: float | None
    period_ratio: float | None  # recovered / true; None if either is missing (or true == 0)
    top_score: float | None
    tau: float | None  # this candidate's own tau_q (matched_fpr_threshold), for context
    status: str | None  # raw row status ("exact" / "harmonic" / "not_recovered" / None)


def classify_miss(row: dict, tau: float) -> MissKind | None:
    """Classify one non-control stage3 row as a miss kind, or None when the row is actually a
    thresholded recovery (not a miss at all). Order of checks (most-diagnostic-first):

    1. `row.get("crashed", False)` -> "crashed". The `crashed` key is a Phase 1.1 addition to the
       row dict (funnel.py, both the live-write and resume-reconstruction sites) marking a row
       that was appended after an IN-WORKER sandbox exception. A row with no `crashed` key (every
       row persisted before this PR) is treated as `False` -- back-compat for legacy rows.

       IMPORTANT LIMITATION (docs/phase1_plan_review.md section A.7): this can only ever catch
       IN-WORKER exceptions, because that is the only crash path that still produces a row to
       classify. When the sandbox worker POOL kills a candidate itself -- a timeout or an OOM,
       resolved via `sandbox/pool.py::_handle_dead_worker` / the pool's own monitor loop -- the
       work item resolves with `case_flux_result=None`, `true_period` is unknown, and
       `funnel.py`'s crash-row append is gated on `true_period is not None`: NO ROW IS EVER
       APPENDED for that case. Such pool-level kills are therefore not merely misclassified here,
       they are structurally INVISIBLE to `classify_miss`/`concrete_misses` -- there is no row in
       `stage3_raw_rows` for them to look at. This is a real, permanent limitation of computing
       misses from `stage3_raw_rows` alone; fixing it would mean sourcing crash info from
       `evaluation_events` instead (a bigger change, out of scope for this PR per the review).
    2. `top_score is None` -> "no_candidate": the candidate returned no detection at all.
    3. `status` in the recovered statuses and `top_score <= tau` -> "below_own_threshold": found
       it, but its own score didn't clear its own detection threshold. The comparison is
       non-strict on purpose -- it is the exact complement of `_row_recovered`'s strict
       `top_score > tau`, so a row sitting exactly ON tau is classified as a miss here, matching
       how it is scored in fitness.
    4. Otherwise, if `status` is in the recovered statuses (so top_score > tau): this is a real
       recovery, not a miss -- returns None.
    5. Otherwise -> "wrong_period" (covers `status == "not_recovered"` with any top_score,
       including a recovered_period_days that happens to be a rational multiple of true_period_days
       -- see the MissKind docstring on why that is not a separate class)."""
    if row.get("crashed", False):
        return "crashed"
    top_score = row.get("top_score")
    if top_score is None:
        return "no_candidate"
    status = row.get("status")
    if status in _RECOVERED_STATUSES:
        if float(top_score) <= tau:
            return "below_own_threshold"
        return None  # genuinely recovered above its own threshold -- not a miss
    return "wrong_period"


# Phase 3 (docs/ROADMAP.md 3.1): a coarse, best-guess mapping from a miss kind to the pipeline
# stage(s) most likely responsible, gated behind `PromptingConfig.include_pipeline_skeleton_block`
# (llm/prompts.py::build_program_block's `stage_hints` param) -- only rendered alongside the
# skeleton block that actually teaches the model these stage names. "crashed" has no reliable
# stage attribution (a crash can originate anywhere in the module, including import/setup code
# outside any named stage), so it maps to None rather than a guess.
MISS_KIND_STAGE_HINT: dict[str, str | None] = {
    "no_candidate": "detrend/search",
    "wrong_period": "search",
    "below_own_threshold": "combine/calibrate",
    "crashed": None,
}


# Most-actionable-first order used by concrete_misses' round-robin stratification.
_MISS_KIND_ORDER: tuple[MissKind, ...] = (
    "below_own_threshold",
    "wrong_period",
    "no_candidate",
    "crashed",
)


def concrete_misses(rows: list[dict] | None, q: float, limit: int = 8) -> list[ConcreteMiss]:
    """Up to `limit` concrete per-example misses from `rows` (a candidate's `stage3_raw_rows`),
    for prompt display. Pure, deterministic, no RNG. `DISPLAY_CASES` rows only (weak/moderate/
    easy -- an allowlist, so no future non-injected case can leak in). `tau` is derived via
    `matched_fpr_threshold(rows, q)`; returns `[]` when `rows` is empty/None, when `limit <= 0`
    (the "0 = off" convention shared with `PromptingConfig.concrete_misses_limit`), or when `tau`
    is undefined (no control rows at all).

    Stratified across whichever miss kinds are actually present: round-robin over
    `_MISS_KIND_ORDER` (below_own_threshold, wrong_period, no_candidate, crashed --
    most-actionable-first, see `classify_miss`'s docstring for the rationale), taking one item per
    kind per round until `limit` is reached. Within a kind, items are sorted ascending by
    `nominal_depth_ppm` (shallowest first -- the weak tier is where recall is lost; missing depths
    sort last), ties broken by `(tic_id, seed, case)` for full determinism regardless of input
    order."""
    if not rows or limit <= 0:
        return []
    tau = matched_fpr_threshold(rows, q)
    if tau is None:
        return []

    misses_by_kind: dict[MissKind, list[ConcreteMiss]] = {k: [] for k in _MISS_KIND_ORDER}
    for row in rows:
        # Allowlist, not "skip the control case" -- same reasoning as `partial_auc`'s positive
        # selection above. A `real_far` row (Phase 5.5-F) has no ground-truth period and no
        # injected depth, so classifying it as a "miss" and showing it to the LLM as a concrete
        # example to fix would be actively misleading: not detecting anything on inverted real
        # noise is the CORRECT outcome there. No-op on today's row sets.
        if row.get("case") not in DISPLAY_CASES:
            continue
        kind = classify_miss(row, tau)
        if kind is None:
            continue
        injected_rp_rs = row.get("injected_rp_rs")
        nominal_depth_ppm = (
            (float(injected_rp_rs) ** 2) * 1e6 if injected_rp_rs is not None else None
        )
        true_period = row.get("true_period_days")
        recovered_period = row.get("recovered_period_days")
        ratio = (
            recovered_period / true_period
            if recovered_period is not None and true_period is not None and true_period != 0
            else None
        )
        top_score = row.get("top_score")
        misses_by_kind[kind].append(
            ConcreteMiss(
                tic_id=str(row.get("tic_id")),
                seed=int(row.get("seed")),
                case=str(row.get("case")),
                kind=kind,
                nominal_depth_ppm=nominal_depth_ppm,
                true_period_days=true_period,
                recovered_period_days=recovered_period,
                period_ratio=ratio,
                top_score=float(top_score) if top_score is not None else None,
                tau=tau,
                status=row.get("status"),
            )
        )

    for kind in _MISS_KIND_ORDER:
        misses_by_kind[kind].sort(
            key=lambda m: (
                m.nominal_depth_ppm if m.nominal_depth_ppm is not None else math.inf,
                m.tic_id,
                m.seed,
                m.case,
            )
        )

    result: list[ConcreteMiss] = []
    cursor = dict.fromkeys(_MISS_KIND_ORDER, 0)
    while len(result) < limit:
        appended = False
        for kind in _MISS_KIND_ORDER:
            bucket = misses_by_kind[kind]
            i = cursor[kind]
            if i < len(bucket):
                result.append(bucket[i])
                cursor[kind] = i + 1
                appended = True
                if len(result) >= limit:
                    break
        if not appended:
            break
    return result
