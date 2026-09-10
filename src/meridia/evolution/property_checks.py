"""Phase 3 (docs/ROADMAP.md, item 3.2): property/invariant checks beyond fitness score, run cheaply
at stage1 -- constant-score rejection, time-shift invariance, determinism.

The failure mode this converts: a candidate that scores an "interesting" recall number for the
wrong reason -- e.g. always returns the same score regardless of input (a bug, not a genuinely
score-agnostic detector), or whose result silently depends on unseeded randomness (a candidate
calling `np.random.default_rng()` with no seed argument, which `sandbox/worker.py::
_seed_rng_for_item`'s per-item RNG pinning cannot reach -- see that function's docstring) -- would
previously surface as a silent "wrong idea" outcome (a plausible-looking but meaningless recall
number). This module gives that outcome a typed, actionable "broken code" classification instead,
mirroring the existing Phase 1.3 failure-artifact pattern (`evolution/failure_artifacts.py`).

Pure functions only, no I/O (except `load_property_check_config`'s file read, which is the one
concession every other `load_*_config` function in this codebase makes) -- mirrors
`failure_artifacts.py`'s "pure functions" convention so these checks stay testable/replayable in
isolation, independent of the funnel/sandbox machinery that calls them.

Anti-false-positive design, each rule load-bearing (a false stage1 rejection destroys a whole
candidate for a reason that was never actually broken code):

- `check_constant_score`: only a violation with enough non-None injected-case scores to
  distinguish "identical by bug" from "identical by coincidence of a tiny sample". All-None scores
  (a detector that never returns a candidate) is a bad detector, not broken code -- not a
  violation; stage1's normal recall-based accounting already handles that outcome.
- `check_time_shift`: `None` (not evaluated) whenever there is nothing to compare against
  (`baseline_period is None` -- the baseline probe itself found nothing, so a time-shift
  comparison would be meaningless, not informative).
- `check_determinism`: exact equality, zero tolerance, deliberately -- this check exists
  specifically to catch a candidate whose result depends on entropy the sandbox's own per-item
  seeding cannot pin down, so any behavioral drift at all (down to the last bit of a float) is by
  definition the failure mode being probed for.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

PropertyCheckKind = Literal["constant_score", "time_shift_variance", "nondeterministic"]


class PropertyCheckConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Master switch. False (the default) makes every check in this module and its funnel
    # integration a complete no-op -- this PR lands the mechanism fully functional but inert,
    # per docs/ROADMAP.md Phase 3 item 3.2's staged rollout.
    enabled: bool = False

    constant_score_enabled: bool = True
    # Stage1 runs `stage1_n_dev_stars` (default 3) dev stars x the 3 injected pre-stage3 cases
    # (easy/moderate/weak) = 9 injected rows by default (configs/funnel.yaml) -- 4 is comfortably
    # below that, giving real headroom before this check would ever ask for more items than a
    # default-configured stage1 actually produces.
    constant_score_min_items: int = 4
    # Relative to max(1, |median|) -- see check_constant_score. 1e-9 catches genuinely constant
    # output (bit-for-bit or near enough to be floating-point noise around one fixed value)
    # without catching legitimate scores that happen to cluster tightly.
    constant_score_rel_spread: float = 1e-9

    time_shift_enabled: bool = True
    # Shifts the probe's time axis by this many days (a uniform ADDITIVE shift applied to every
    # sample) before re-detection. This does NOT change relative phase, sampling cadence, or curve
    # shape -- every point moves by the same amount, so nothing about the transit's shape relative
    # to its own timestamps is altered, and no data leaves the observing baseline either. What this
    # probe actually exercises: (1) a detector that (bug-prone) keys its period/epoch computation
    # off ABSOLUTE epoch/BTJD rather than relative timing within the input array -- a genuine
    # detector's recovered PERIOD should be invariant to where the time axis starts; (2) RNG-seed
    # sensitivity, since `sandbox/worker.py::_seed_rng_for_item` derives its per-item seed from the
    # time array's bytes -- shifting time changes that seed, so this probe also perturbs whatever
    # a seeded-but-still-behaviorally-sensitive candidate does with that seed. 13.7 (roughly half a
    # ~27-day TESS sector) is an arbitrary-but-substantial offset, large enough that an
    # epoch-dependent bug's effect wouldn't be dismissible as numerical noise.
    time_shift_days: float = 13.7
    # A period-recovery invariance check: shifting the time axis should not change the RECOVERED
    # PERIOD (transit period is a property of the star system, not of when you started watching).
    time_shift_period_rel_tolerance: float = 0.05

    determinism_enabled: bool = True


@dataclass(frozen=True)
class PropertyViolation:
    kind: PropertyCheckKind
    detail: str


def check_constant_score(
    stage1_rows: list[dict], cfg: PropertyCheckConfig
) -> PropertyViolation | None:
    """Violation iff there are `>= cfg.constant_score_min_items` non-None `top_score` values among
    INJECTED stage1 rows, and their spread is `<= cfg.constant_score_rel_spread *
    max(1, |median|)`. A row counts as injected when `injected_rp_rs is not None`.

    That row-field test is safe HERE and is deliberately left as-is, but the reasoning it used to
    give was wrong and would mislead anyone copying it: it claimed to mirror "`rp_rs is None`
    means control everywhere in this codebase", which stopped being true when Phase 5.5-F added
    the `real_far` case (also `rp_rs=None`, also `injected_rp_rs=None`, but NOT a control -- see
    evaluation/benchmark.py::CaseKind). This function is unaffected only because it runs on
    STAGE1 rows and real_far is a stage3-only sub-pass, so no real_far row can ever reach it. If
    that ever changes, this must dispatch on the case kind, not on a null field. Do not
    generalize this pattern to any function that sees stage3 rows.

    All-None scores (fewer than `min_items` non-None values, including zero) are NOT a violation --
    that's a detector that never found anything, a legitimate (if bad) outcome, not evidence of
    broken/constant-output code."""
    if not cfg.constant_score_enabled:
        return None
    scores = [
        row["top_score"]
        for row in stage1_rows
        if row.get("injected_rp_rs") is not None and row.get("top_score") is not None
    ]
    if len(scores) < cfg.constant_score_min_items:
        return None
    lo, hi = min(scores), max(scores)
    spread = hi - lo
    sorted_scores = sorted(scores)
    n = len(sorted_scores)
    mid = n // 2
    median = sorted_scores[mid] if n % 2 else (sorted_scores[mid - 1] + sorted_scores[mid]) / 2.0
    tolerance = cfg.constant_score_rel_spread * max(1.0, abs(median))
    if spread <= tolerance:
        return PropertyViolation(
            kind="constant_score",
            detail=(
                f"top_score identical (or near-identical) across {n} injected stage1 items: "
                f"spread={spread:.3g}, median={median:.3g}"
            ),
        )
    return None


def check_time_shift(
    baseline_period: float | None,
    shifted_period: float | None,
    cfg: PropertyCheckConfig,
) -> PropertyViolation | None:
    """`None` whenever `baseline_period is None` -- nothing to compare the shift probe against, so
    no verdict can be reached (not a violation, not a pass). Otherwise a violation when the shifted
    probe found nothing at all (`shifted_period is None`, baseline existing), or when both exist
    but the recovered period drifted by more than `cfg.time_shift_period_rel_tolerance` relative to
    the baseline -- a genuine detector should recover the same orbital period regardless of when in
    the observing window it started looking."""
    if not cfg.time_shift_enabled:
        return None
    if baseline_period is None:
        return None
    if shifted_period is None:
        return PropertyViolation(
            kind="time_shift_variance",
            detail=(
                f"baseline recovered period={baseline_period:.6g} days, but the time-shifted "
                f"probe (shift={cfg.time_shift_days:g}d) recovered nothing"
            ),
        )
    rel_diff = abs(shifted_period - baseline_period) / max(1e-12, abs(baseline_period))
    if rel_diff > cfg.time_shift_period_rel_tolerance:
        return PropertyViolation(
            kind="time_shift_variance",
            detail=(
                f"recovered period changed under a {cfg.time_shift_days:g}d time shift: "
                f"baseline={baseline_period:.6g}, shifted={shifted_period:.6g} "
                f"(rel diff {rel_diff:.3g} > tolerance {cfg.time_shift_period_rel_tolerance:.3g})"
            ),
        )
    return None


def check_determinism(
    first: tuple[float | None, float | None],
    repeat: tuple[float | None, float | None],
    cfg: PropertyCheckConfig,
) -> PropertyViolation | None:
    """Exact equality of `(top_period, top_score)` between two independent sandbox executions of
    the SAME (unshifted) input -- zero tolerance is deliberate, see module docstring. Both tuples
    come from genuinely fresh sandbox invocations (`sandbox/worker.py::_run_detection` re-execs the
    candidate module fresh per item regardless of case label), so any drift is real behavioral
    non-determinism, not a stale cache artifact.

    Takes `cfg` and self-gates on `cfg.determinism_enabled`, matching `check_constant_score`/
    `check_time_shift`'s own self-gating convention -- so a future second call site can't forget to
    check the dial itself."""
    if not cfg.determinism_enabled:
        return None
    if first != repeat:
        return PropertyViolation(
            kind="nondeterministic",
            detail=f"repeated identical input produced different results: {first} != {repeat}",
        )
    return None


def format_property_violations(violations: list[PropertyViolation]) -> str:
    """Renders as `"property check failed: <kind> (<detail>); <kind> (<detail>); ..."` -- the
    leading `"property check failed"` substring is exactly what `failure_artifacts.py::
    classify_failure_kind`'s matcher table looks for (see `_ERROR_KIND_MATCHERS`), so this string
    is the load-bearing contract between the two modules; a cross-module test
    (`test_property_checks.py`) asserts they actually agree."""
    parts = [f"{v.kind} ({v.detail})" for v in violations]
    return "property check failed: " + "; ".join(parts)


def load_property_check_config(path: Path) -> PropertyCheckConfig:
    return PropertyCheckConfig.model_validate(yaml.safe_load(Path(path).read_text()))
