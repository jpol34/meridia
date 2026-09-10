"""Phase A (docs/ROADMAP.md): BLS<->TLS rank-correlation diagnostic.

"Correlate BLS vs TLS" does NOT require scoring every evolved candidate's own detector against
TLS. `ensure_baseline_rows` and `ensure_reference_rows` already independently produce two row
sets -- BLS's `baseline_cache.val_raw_rows` and TLS's `reference_cache.val_raw_rows` -- over the
IDENTICAL `(tic_id, case, seed)` validation universe, because both are computed against the same
`manifest_hash:funnel_config_hash:seed` scope. This module is a join-and-correlate over those two
already-cache-shaped row sets, not a new per-candidate TLS evaluation path.

`n_items` covers the FULL stage3 row universe the two row sets share after the join -- not just
the three named difficulty tiers (`weak`/`moderate`/`easy`). `stage3_rows_for_trusted_detector`
(loop.py) unconditionally appends `control` rows and, when `FunnelConfig.real_far_enabled`,
`real_far` rows on top of the difficulty-tier rows, for both the BLS and TLS paths alike -- the
join itself is still valid (control/real_far rows carry the same `(tic_id, case, seed)` keys on
both sides), but `n_items` will be larger than `n_items_weak + n_items_moderate + n_items_easy`.
`TlsCorrelationStats` carries explicit `n_items_control`/`n_items_real_far` fields (rather than
leaving the discrepancy to be inferred from a docstring) so the first real run's printed numbers
don't read as an unexplained gap.

QUARANTINE INVARIANT (docs/ENDPOINT.md): no value produced by this module -- `TlsCorrelationStats`
itself, any of its fields, or any intermediate computed here -- may ever be formatted into
`diagnostic_metadata_notes` or any other prompt-facing string list, or otherwise reach
`src/meridia/llm/prompts.py` in any form (see the matching comments at loop.py's
`_diagnostic_metadata_notes` construction sites). This module's output is operator-facing only:
`run_health.py`, the `meridia tls-correlation-check` CLI command, and the dashboard are allowed to
name TLS and its numbers openly (as BLS already is in the system prompt today); the LLM-facing
prompt path is not. `tests/test_llm_prompts.py` enforces the import side of this (an AST check
that `prompts.py` never imports this module) as the primary, structural defense -- see that test's
docstring for the residual gap a purely structural check cannot close (a pre-formatted string
crossing the module boundary as inert data) and the accepted mitigation for it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from scipy import stats

from meridia.evolution.fitness import _clears_tau

_CONTROL_CASE = "control"
_REAL_FAR_CASE = "real_far"


@dataclass
class TlsCorrelationStats:
    """One BLS<->TLS rank-correlation report over a validation split's joined stage3 universe.

    `n_items` is the full joined universe (difficulty tiers + control + real_far, when present) --
    see this module's docstring. `kendall_tau`/`kendall_pvalue` are the headline/flag-trigger
    statistic (more robust than Spearman at the small N a single validation split realistically
    gives); `spearman_rho`/`spearman_pvalue` are secondary. `weak_case_spearman_rho` restricts the
    Spearman computation to `case == "weak"` rows only -- the difficulty tier Hippke & Heller
    (2019) identifies as BLS's specific blind spot. `recovery_concordance` is the fraction of
    joined items where BLS's and TLS's own matched-FPR pass/fail calls (each against that
    detector's OWN `tau_bls`/`tau_tls` threshold, not a shared one) agree -- `None` when either
    threshold is unavailable. The correlation fields are `None` when there are fewer than 2
    scoreable joined items (scipy's rank-correlation functions are undefined below that) or when
    one side's scores carry zero variance across the joined items (a constant array has no rank
    to correlate -- scipy reports this as NaN with a ConstantInputWarning; normalized to `None`
    here)."""

    n_items: int
    n_items_weak: int
    n_items_moderate: int
    n_items_easy: int
    n_items_control: int
    n_items_real_far: int
    n_items_dropped_asymmetric: int
    spearman_rho: float | None
    spearman_pvalue: float | None
    kendall_tau: float | None
    kendall_pvalue: float | None
    weak_case_spearman_rho: float | None
    recovery_concordance: float | None


def _row_key(row: dict) -> tuple:
    return (row.get("tic_id"), row.get("case"), row.get("seed"))


def _none_if_nan(value: float) -> float | None:
    """scipy's rank-correlation functions return NaN (with a ConstantInputWarning), not a raised
    error, when one side's scores carry zero variance (every joined item scored identically) --
    normalized to None here so `None` uniformly means "undefined", and so a NaN never reaches
    sqlite (where round-tripping a NaN through a REAL column is not guaranteed)."""
    value = float(value)
    return None if math.isnan(value) else value


def compute_tls_correlation(
    bls_rows: list[dict],
    tls_rows: list[dict],
    tau_bls: float | None,
    tau_tls: float | None,
    *,
    log: Callable[[str], None] | None = None,
) -> TlsCorrelationStats:
    """Join `bls_rows`/`tls_rows` on `(tic_id, case, seed)` and correlate their `top_score`
    columns via `scipy.stats.spearmanr` and `scipy.stats.kendalltau` (`variant='b'`, ties-aware).

    Rows present on only one side (a per-star benchmark failure on either detector's pass) are
    dropped from the join and logged via `log` (if given), not silently absorbed into `n_items`.
    A joined row whose `top_score` is `None` on either side (that detector found no candidate at
    all) is counted in `n_items` and its tier breakdown, but excluded from every
    correlation/concordance statistic -- there is no rank to compare.

    `tau_bls`/`tau_tls`: each detector's OWN matched-FPR score threshold (F(q)'s `threshold`,
    `evolution/fitness.py::matched_fpr_threshold` -- what `Archive.seed_baseline`/`Archive.score`
    already compute and store as `ScoredRows.threshold`), reused here rather than reimplemented,
    needed only for the secondary `recovery_concordance` stat."""

    def _log(msg: str) -> None:
        if log:
            log(msg)

    bls_by_key = {_row_key(r): r for r in bls_rows}
    tls_by_key = {_row_key(r): r for r in tls_rows}
    common_keys = set(bls_by_key) & set(tls_by_key)
    dropped_keys = (set(bls_by_key) | set(tls_by_key)) - common_keys
    if dropped_keys:
        _log(
            f"TLS correlation join: {len(dropped_keys)} row(s) present on only one side of the "
            "BLS/TLS row sets dropped from the join (per-star benchmark failure on one side)"
        )

    n_items_weak = sum(1 for k in common_keys if k[1] == "weak")
    n_items_moderate = sum(1 for k in common_keys if k[1] == "moderate")
    n_items_easy = sum(1 for k in common_keys if k[1] == "easy")
    n_items_control = sum(1 for k in common_keys if k[1] == _CONTROL_CASE)
    n_items_real_far = sum(1 for k in common_keys if k[1] == _REAL_FAR_CASE)

    scored_pairs: list[tuple[float, float, str]] = []
    for key in common_keys:
        bls_score = bls_by_key[key].get("top_score")
        tls_score = tls_by_key[key].get("top_score")
        if bls_score is None or tls_score is None:
            continue
        scored_pairs.append((bls_score, tls_score, key[1]))

    if len(scored_pairs) >= 2:
        bls_scores = [p[0] for p in scored_pairs]
        tls_scores = [p[1] for p in scored_pairs]
        spearman_result = stats.spearmanr(bls_scores, tls_scores)
        spearman_rho = _none_if_nan(spearman_result.correlation)
        spearman_pvalue = _none_if_nan(spearman_result.pvalue)
        kendall_result = stats.kendalltau(bls_scores, tls_scores, variant="b")
        kendall_tau = _none_if_nan(kendall_result.correlation)
        kendall_pvalue = _none_if_nan(kendall_result.pvalue)
    else:
        spearman_rho = spearman_pvalue = kendall_tau = kendall_pvalue = None

    weak_pairs = [(b, t) for b, t, c in scored_pairs if c == "weak"]
    if len(weak_pairs) >= 2:
        weak_result = stats.spearmanr([p[0] for p in weak_pairs], [p[1] for p in weak_pairs])
        weak_case_spearman_rho = _none_if_nan(weak_result.correlation)
    else:
        weak_case_spearman_rho = None

    if tau_bls is not None and tau_tls is not None and scored_pairs:
        # Reuses fitness.py's _clears_tau (strict >) rather than a local `>=` -- the codebase's own
        # docstring there calls this "THE single definition," precisely because tau is itself one
        # of the observed scores (matched_fpr_threshold returns the k-th largest control score), so
        # a row whose score sits exactly on tau is a real, non-degenerate case this must classify
        # consistently with every other tau comparison in the codebase (see fitness.py:265-271).
        agreements = sum(
            1 for b, t, _c in scored_pairs if _clears_tau(b, tau_bls) == _clears_tau(t, tau_tls)
        )
        recovery_concordance = agreements / len(scored_pairs)
    else:
        recovery_concordance = None

    return TlsCorrelationStats(
        n_items=len(common_keys),
        n_items_weak=n_items_weak,
        n_items_moderate=n_items_moderate,
        n_items_easy=n_items_easy,
        n_items_control=n_items_control,
        n_items_real_far=n_items_real_far,
        n_items_dropped_asymmetric=len(dropped_keys),
        spearman_rho=spearman_rho,
        spearman_pvalue=spearman_pvalue,
        kendall_tau=kendall_tau,
        kendall_pvalue=kendall_pvalue,
        weak_case_spearman_rho=weak_case_spearman_rho,
        recovery_concordance=recovery_concordance,
    )
