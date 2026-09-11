from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from meridia.evolution.fitness import ConcreteMiss

from meridia.evolution.failure_artifacts import FailureArtifact, render_failure_artifacts
from meridia.evolution.fitness import MISS_KIND_STAGE_HINT
from meridia.injection.sampling import _PERIOD_MAX_DAYS, _PERIOD_MIN_DAYS

SYSTEM_PROMPT = """\
You are an algorithm researcher improving a transit-detection pipeline for TESS light curves.

You must respond with exactly this format, nothing else:

<hypothesis>
One or two sentences: what you think is wrong with the current approach, and what you're
changing.
</hypothesis>

<approach>
One word, the single pipeline stage your change primarily targets:
detrend | search | combine | veto | calibrate
</approach>

```python
<a single, complete, self-contained Python module>
```

Rules for the Python module:
- It must define a module-level variable named `DETECTOR` -- an object with `name: str`,
  `version: str`, and a method `detect(time, flux, flux_err) -> DetectionResult`, matching the
  interface:

    from meridia.detectors.base import Candidate, DetectionResult

    class MyDetector:
        name = "my_detector"
        version = "0.1.0"

        def detect(self, time, flux, flux_err=None) -> DetectionResult:
            ...
            return DetectionResult(
                detector_name=self.name,
                detector_version=self.version,
                candidates=[Candidate(period_days=..., epoch_btjd=..., duration_days=...,
                                       depth_ppm=..., score=..., rank=1), ...],
                runtime_seconds=...,
                metadata={},  # only bool/int/float/str values, small
            )

    DETECTOR = MyDetector()

- `candidates` should be ranked best-first (rank=1 is the top candidate). `Candidate.rank` must
  be >= 1 -- it is validated the moment you construct the object, so do not build candidates with
  a placeholder rank (e.g. `rank=0`) and reassign it in a later pass; assign the real 1-indexed
  rank at construction time (e.g. sort your results first, then build each `Candidate` from its
  final position).
- The evaluator compares your top candidate's `period_days` to hidden ground truth -- you do
  not receive ground truth, and must not try to access it.
- `metadata` values must be plain bool/int/float/str only (no lists/dicts/arrays), and small.
- You may import numpy, scipy, astropy, sklearn, pandas, pywt (and any of their submodules),
  `meridia.detectors.base`, and most of the Python standard library (e.g. math, itertools,
  collections, functools, dataclasses, typing, time, random, heapq, statistics, bisect,
  enum, warnings, array). Process/filesystem/network modules -- os, sys, subprocess, socket,
  shutil, pathlib, io, urllib, pickle, threading, multiprocessing, and a few others in the
  same family -- are rejected, along with any use of
  open/eval/exec/__import__/compile/getattr(..., "__...__") or access to a dunder attribute
  like `.__globals__`/`.__subclasses__`. All of this is rejected before your code ever runs.
  Use `time.perf_counter()` to measure `runtime_seconds`.
- You don't have to just tweak the existing BLS-based approach -- sklearn is available for
  structurally different strategies (e.g. an ensemble over multiple detrending/search methods, a
  learned classifier or anomaly-detection step over periodogram peaks, GP-style smoothing via
  sklearn.gaussian_process) if you think a different structure would perform better than a BLS
  variant.
- Runtime budget: a single `detect()` call (one star/case/seed) is killed if it exceeds ~20
  seconds, and your candidate as a whole is rejected once its evaluations sum past ~4800 seconds
  across the full run (hundreds of `detect()` calls). Compute itself is cheap -- a heavier search
  (finer period grid, more expensive objective, multiple passes) is fine as long as a single call
  comfortably clears the 20s mark with margin; it's summing past the aggregate budget across many
  calls that gets a candidate rejected, not any one call being slow.
- Your candidates' `score` values are compared against your scores on transit-FREE light curves:
  a detection only counts if its score clears a high quantile of your own scores on signal-free
  data. Scores must therefore be meaningful detection statistics that separate real signals from
  noise -- not ranks, not constants. A detector that scores everything highly gains nothing.
- Do not add explanatory prose outside the <hypothesis> tag, the <approach> tag, and the code
  block.
- The `<approach>` tag is a one-word self-classification used for bookkeeping only; it never
  affects your score. If your change genuinely spans stages, name the one it changes most.
"""

# Realistic-expectations note (docs/phase1_plan_draft.md Section 1.5, review items A.3/C).
# Phase 5.5-E (2026-09) previously "corrected" this text to say periods run [2,10] days and
# transits are "guaranteed >= 2", on the theory that the prompt had drifted out of sync with
# `injection/sampling.py`. That was backwards: `injection/sampling.py::_PERIOD_MIN_DAYS`/
# `_PERIOD_MAX_DAYS` were themselves wrong (hardcoded to [2,10] since the project's first commit,
# never matching the documented/intended [0.5,15] day range or BLSDetector's actual search grid).
# The sampler has since been fixed (v3, see sampling.py's version-history comment) to sample the
# full [0.5,15] day range with deterministic stratified sampling; this reverts the 5.5-E
# "correction" back to describing that real range, which does now produce genuine N=1 cases (no
# longer "guaranteed >= 2" -- see `_MIN_OBSERVED_TRANSITS` below). The block below is framed
# accordingly (ideas to consider, not a checklist) and is deliberately kept free of the excluded
# reference detector's own template-refit/chi-squared-landscape technique (docs/ENDPOINT.md
# quarantine) -- see the closing paragraph and `test_prompt_scaffolding_never_names_tls` in
# tests/test_llm_prompts.py.
#
# Sourced from `injection/sampling.py`'s actual constants (not restated as disconnected magic
# numbers) so this prompt text can't silently drift out of sync with the sampler again --
# `_SECTOR_BASELINE_DAYS`/`_MIN_OBSERVED_TRANSITS`/`_CEILING_CITED_N` are this module's own
# illustrative constants (sampling.py has no equivalent named minimum-transit constant), not
# values sampling.py itself exposes. `_CEILING_CITED_N` is deliberately a separate constant from
# `_MIN_OBSERVED_TRANSITS`: the 50-60% completeness-ceiling figure below is an N=2 literature
# result (independently pinned by `completeness_regimes.py`'s `FEW_EVENT_MAX_N=2`), not an N=1
# one, so it must not move if `_MIN_OBSERVED_TRANSITS` ever changes again.
_SECTOR_BASELINE_DAYS = 27
_MIN_OBSERVED_TRANSITS = 1
_CEILING_CITED_N = 2
_MAX_OBSERVED_TRANSITS_APPROX = round(_SECTOR_BASELINE_DAYS / _PERIOD_MIN_DAYS)

_REGIME_FACTS_PARAGRAPH = (
    f"Regime facts. Each star has a single TESS sector (~{_SECTOR_BASELINE_DAYS} days) at "
    f"2-minute cadence; injected periods run {_PERIOD_MIN_DAYS:g}-{_PERIOD_MAX_DAYS:g} days, so "
    f"the number of observed transits N ranges from roughly {_MAX_OBSERVED_TRANSITS_APPROX} down "
    f'to as few as {_MIN_OBSERVED_TRANSITS}. The hard "weak" tier concentrates at '
    f"the few-transit, shallow-depth end of that range. Realistically, the literature's own "
    f"completeness ceiling for N={_CEILING_CITED_N} observed transits at typical planet "
    f"sizes is only about 50-60% -- some fraction of the weak cases may be genuinely undetectable "
    f"at single-sector SNR no matter the algorithm. Don't over-fit chasing every last one of "
    f"those; a detector that is honest about its own uncertainty on them is doing the right thing."
)

DOMAIN_SCIENCE_BLOCK = (
    """\
Domain notes on TESS single-sector transit detection

The following are ideas to consider, not a checklist -- pick whatever your hypothesis actually
needs. The population is already prone to collapsing onto one recipe; a detector that implements
every item below is not the goal, and a detector that implements none of them but has a clear,
well-tested idea is fine too.

"""
    + _REGIME_FACTS_PARAGRAPH
    + """

A. SES-first detection strategy (priority 1). Build around a per-cadence, duration-gridded,
noise-whitened single-event statistic (SES): for each candidate time t and trial duration D, the
matched-filter response of a box (top-hat) dip against the detrended flux, normalized by the local
noise so SES(t, D) is in sigma units (estimate local noise per segment, e.g. a robust MAD of
nearby residuals, or a per-cadence flux_err-weighted scheme). Periodic detection is then the
combination of per-event statistics along a period/epoch grid -- e.g. a depth-weighted combination
with weights w_n (larger w_n for a more precisely measured event n), significance ~ sum(w_n *
depth_n) / sqrt(sum(w_n)), or a simple quadrature sum of per-event SES/N -- rather than a
periodogram that implicitly needs two or more events to build power. This works down to N=1, where
the combined statistic reduces to the single event's own SES. Whatever you build, keep the score a
calibrated, sigma-like statistic: the evaluator thresholds you against your OWN scores on
transit-free control curves, so a score that isn't a real detection statistic (a rank, a constant,
an uncalibrated magnitude) buys nothing even when it's numerically large on real signal.

B. N-aware per-event vetoes. Apply only what's valid at the observed N for a given star -- a veto
tuned for a many-transit regime can reject real planets outright at N=2-3, where a single event
being slightly different from the rest is expected sampling noise, not evidence of a false alarm.
  - N >= 2, depth-consistency / leave-strongest-out (subsumes odd-even checks). With per-event
    depths A_n and inverse-variance weights w_n = 1/sigma_n^2, let m be the index of the strongest
    event and A_rest the w-weighted mean depth of the rest. A reasonable heuristic statistic is
    T = (A_m - A_rest) / sqrt(1/w_m + 1/sum_{n != m} w_n), rejecting when T is large relative to a
    Bonferroni-style threshold that accounts for testing N different "strongest" choices (roughly
    the inverse-normal quantile at 1 - 0.01/N). Treat the exact threshold as tunable, not gospel.
  - N >= 3, transit-significance-consistency check. If all events truly share one depth, event n
    should carry an expected share of the combined significance proportional to its own weight:
    E_n ~ w_n / sqrt(sum(w_i^2)) * (combined significance), with w_n ~ 1/sigma_n. Comparing
    observed per-event SNR_n against E_n with a chi-squared statistic on N degrees of freedom and
    rejecting at p < 0.01 is a standard consistency test in this literature; Robnik et al. (2026)
    report roughly +52% true-positive probability at fixed false-alarm probability from using a
    fixed-p chi-squared consistency test like this one (not a threshold that scales with SNR).
  - N >= 3, single-event-domination pre-filter. If one event accounts for the large majority of
    the combined detection significance (very roughly 85-90% or more), treat the candidate with
    suspicion -- scattered light and momentum-dump edges tend to produce exactly this pattern.
  - N <= 5, long-period "nearby comparable feature" check. For each event, search a window of a
    few transit durations around it for another dip or bump of comparable size; if one exists, the
    event may be ordinary variability or systematics rather than a transit. This is explicitly a
    long-period test only -- near useless once the search window starts overlapping itself at
    short period.
  - N = 1, no consistency veto is possible (there's only one event to compare to). Instead lean on
    the SES's own calibrated significance plus a model-comparison check at the event itself: fit
    the local window with a handful of alternative models (a box dip, a step, a single-cadence
    outlier, smooth local variability) and require the transit-shaped model to win by a real
    margin (BIC or delta-chi-squared), in the spirit of the single-transit approach in Foreman-
    Mackey et al. (2016). Also treat events sitting right at a data-gap edge with extra suspicion.

C. Segmented, gap-aware detrending. A Wotan-style sliding-window robust location filter (Tukey
biweight, window a few times your longest trial duration) works well, but should not run as one
continuous filter across the whole sector: split into segments at data gaps (mask cadences with a
non-zero QUALITY flag when available, otherwise treat long NaN/outlier runs as gaps), breaking at
gaps longer than roughly 2-3 hours, and fit/normalize each segment independently. Downweight the
first ~0.25-0.5 day after any gap -- this is where TESS scattered-light and momentum-dump ramps
concentrate, and an SES peak whose in-transit window straddles a segment boundary should be
discounted or dropped rather than trusted at face value.

D. What NOT to do. Do not reach for a stellar-physics-parameterized transit shape (one that
models the star's own brightness profile across the disk) as your dip model, and do not make a
fitted-shape badness-of-fit your primary detection statistic -- these are deliberately excluded
directions here, not omissions. The plain box/top-hat matched filter in (A) is the intended
starting point; a more elaborate dip shape is not what closes the gap on this benchmark.
"""
)


# Phase 3 (docs/ROADMAP.md 3.1): a recommended (not enforced) named-stage class skeleton, gated
# behind `PromptingConfig.include_pipeline_skeleton_block` -- see `build_system_prompt`. Framed
# explicitly as optional structure, not a requirement, and deliberately kept far from the excluded
# reference detector's own limb-darkened-template/chi-squared-landscape technique (docs/ENDPOINT.md
# quarantine) -- see `tests/test_llm_prompts.py::test_prompt_scaffolding_never_names_tls`, extended
# to cover this block.
PIPELINE_SKELETON_BLOCK = """\
Recommended detector shape (optional)

This is a recommended shape, not a requirement -- collapsing stages together, skipping some
entirely, or writing one plain `detect()` function are all still completely fine. But if you DO
structure your code into named stages, keep these method names: a future version of this system
can then recombine a good `_search` from one program with a good `_veto` from another, which it
can only do if independently-identifiable stages actually exist to recombine.

class MyDetector:
    name = "my_detector"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        clean_time, clean_flux, clean_err = self._detrend(time, flux, flux_err)
        raw_events = self._search(clean_time, clean_flux, clean_err)
        candidates = self._combine(raw_events)
        candidates = self._veto(candidates, clean_time, clean_flux, clean_err)
        candidates = self._calibrate(candidates, clean_time, clean_flux, clean_err)
        # ... build and return a DetectionResult from `candidates`
        ...

    def _detrend(self, time, flux, flux_err):
        \"\"\"Remove stellar/instrumental trends before any transit search runs.\"\"\"
        ...

    def _search(self, time, flux, flux_err):
        \"\"\"Find candidate periodic dip events across a period/duration grid.\"\"\"
        ...

    def _combine(self, raw_events):
        \"\"\"Combine per-event evidence into one periodic-candidate score.\"\"\"
        ...

    def _veto(self, candidates, time, flux, flux_err):
        \"\"\"Apply N-aware consistency checks; reject likely false alarms.\"\"\"
        ...

    def _calibrate(self, candidates, time, flux, flux_err):
        \"\"\"Calibrate scores against the transit-free control distribution.\"\"\"
        ...

DETECTOR = MyDetector()
"""


_REPAIR_SUFFIX = """
Your previous response could not be parsed. Reply again with EXACTLY the format:
<hypothesis>...</hypothesis> followed by <approach>...</approach> followed by a single
```python ... ``` fenced code block, and nothing else.
"""


def build_system_prompt(
    include_domain_science_block: bool = False,
    *,
    include_pipeline_skeleton_block: bool = False,
) -> str:
    """`SYSTEM_PROMPT` unchanged (default) or `SYSTEM_PROMPT` plus `DOMAIN_SCIENCE_BLOCK` when
    the caller's `PromptingConfig.include_domain_science_block` is on (docs/phase1_plan_draft.md
    Section 1.5.1), plus `PIPELINE_SKELETON_BLOCK` when `include_pipeline_skeleton_block` (Phase 3,
    docs/ROADMAP.md 3.1, `PromptingConfig.include_pipeline_skeleton_block`) is on -- keyword-only
    and defaulting to False so every existing positional call site (`build_system_prompt(flag)`)
    and every byte-identity test against flag-off output is unaffected. Both blocks are static
    text -- the whole thing is still cacheable as one 1h-TTL system block (`anthropic_provider.py`);
    this function does not change that."""
    text = SYSTEM_PROMPT
    if include_domain_science_block:
        text = text + "\n" + DOMAIN_SCIENCE_BLOCK
    if include_pipeline_skeleton_block:
        text = text + "\n" + PIPELINE_SKELETON_BLOCK
    return text


def build_validation_repair_message(violations: list[str]) -> str:
    """Feedback for a parseable candidate whose code failed the static safety check
    (`sandbox.validate.validate_candidate_source`) -- a function, not a plain constant like
    `_REPAIR_SUFFIX`, because the specific violations are dynamic per attempt and naming them
    lets the model see exactly what it did wrong instead of guessing."""
    violation_lines = "\n".join(f"- {v}" for v in violations)
    return f"""
Your previous response's code failed a static safety check and cannot run. Specific problem(s):
{violation_lines}

Fix ALL of the above and reply again with EXACTLY the format: <hypothesis>...</hypothesis>
followed by <approach>...</approach> followed by a single ```python ... ``` fenced code block, and
nothing else. Remove any
dead/unreachable code that still contains a forbidden construct (e.g. inside an `if False:`
branch or unused helper) rather than just working around it -- leaving it in place will fail
the same check again.
"""


def build_program_block(
    label: str,
    source_text: str,
    hypothesis: str | None,
    fitness: float | None,
    recall_by_case: dict | None,
    unique_failures: list | None,
    pauc_gate_note: str | None = None,
    *,
    pauc: float | None = None,
    tau: float | None = None,
    q: float | None = None,
    control_score_summary: dict | None = None,
    concrete_misses: list[ConcreteMiss] | None = None,
    failure_artifacts: list[FailureArtifact] | None = None,
    stage_hints: bool = False,
    diagnostic_metadata_notes: list[str] | None = None,
) -> str:
    """One archive program as prompt context: its idea, its thresholded per-case performance,
    the specific items it fails that the best archive member recovers, and its code.

    `pauc_gate_note`: set when this program was blocked from champion promotion for regressing
    pAUC(q) (fitness.py::partial_auc) beyond tolerance (evolution/loop.py's pAUC gate, formerly
    the FPR gate from PR #43, renamed in Phase 0.1) -- surfaced so the LLM sees the concrete
    reason this idea, despite a high F(q), wasn't promoted, instead of silently re-deriving the
    same score-inflation trick. None (the default) omits the line entirely -- the common case for
    a clean program.

    Phase 1.2 (docs/phase1_plan_draft.md section 1.2), all keyword-only, all defaulting to None
    so omitting them renders nothing and existing callers/tests are unaffected: `pauc` (this
    program's own pAUC(q), fitness.py::partial_auc) and `tau` (its own detection threshold,
    fitness.py::matched_fpr_threshold) are rendered together on one line, ONLY when both are
    supplied -- `q` is used purely for the line's own label (`pAUC(q=...)`) and its chance/perfect
    anchors (q/2, 1.0), defaulting to displaying the raw pauc/tau if `q` is omitted alongside them.
    `control_score_summary` (shape {"n", "median", "p90", "max", "n_no_candidate"} -- see
    evolution/fitness.py::control_score_summary, which computes it from `control_scores(rows)`
    EXCLUDING the -inf no-candidate sentinel from median/p90/max and counting it separately as
    `n_no_candidate`; this function only renders what it's given) adds an optional second line,
    rendered only alongside the pauc/tau line (never on its own).

    Phase 1.1 (docs/phase1_plan_draft.md section 1.1): `concrete_misses`
    (evolution/fitness.py::concrete_misses/ConcreteMiss) is a list of specific stage3 rows this
    program missed -- one line each, under a header naming this program's own tau_q. `None`/`[]`
    (the default) renders nothing, for back-compat with every existing caller/test. Caller
    contract (loop.py::_program_block_for, "show-once" rule, docs/phase1_plan_draft.md D8): only
    ever pass this for the PARENT block, never the inspiration block, so the miss table isn't
    double-billed in token cost. Depths are rendered as "nominal depth" -- see
    `ConcreteMiss.nominal_depth_ppm`'s docstring for why "depth" alone would be misleading for a
    grazing-transit injection.

    Phase 1.3 (docs/phase1_plan_draft.md section 1.3): `failure_artifacts` (a list of
    `evolution/failure_artifacts.py::FailureArtifact`) renders a "recent failed attempts" block
    via `render_failure_artifacts` -- one line (plus optional error/stderr-tail continuation
    lines) per artifact. `None`/`[]` (the default) renders nothing. Per D8 (show-once), the
    caller (`evolution/loop.py::_program_block_for`) passes this only when rendering the PARENT
    block, never the inspiration block.

    Phase 5.5-A (docs/ROADMAP.md): `diagnostic_metadata_notes` is a list of pre-formatted,
    one-line-each strings surfacing this program's own detector-computed `DetectionResult.metadata`
    (e.g. a `fallback` flag some detectors set when they silently degrade to a default/backup code
    path -- previously computed by the sandbox and correctly transported all the way to
    `evolution/funnel.py`'s row dicts, but never rendered anywhere a human or the LLM could see it).
    `None`/`[]` (the default) renders nothing. Caller contract mirrors `concrete_misses`/
    `failure_artifacts` (show-once, PARENT block only) -- see `evolution/loop.py::
    _program_block_for`."""
    lines = [f"### {label}"]
    if pauc_gate_note:
        lines.append(f"NOTE: {pauc_gate_note}")
    if hypothesis:
        lines.append(f"Idea: {hypothesis.strip()}")
    if fitness is not None:
        per_case = ""
        if recall_by_case:
            per_case = (
                "  ("
                + ", ".join(
                    f"{case} recall {entry['recall']:.0%}"
                    for case, entry in sorted(recall_by_case.items())
                )
                + ")"
            )
        lines.append(
            f"Fitness F(q) -- thresholded weak/moderate recall at own tau_q: {fitness:.3f}{per_case}"
        )
    if pauc is not None and tau is not None:
        q_label = f"{q:.2f}" if q is not None else "?"
        chance_floor = f"{q / 2:.2f}" if q is not None else "?"
        lines.append(
            f"Score-contrast pAUC(q={q_label}): {pauc:.3f} (chance floor {chance_floor}, "
            f"perfect 1.00) -- own detection threshold tau_q = {tau:.2f}"
        )
        if control_score_summary is not None:
            n = control_score_summary.get("n")
            median = control_score_summary.get("median")
            p90 = control_score_summary.get("p90")
            cs_max = control_score_summary.get("max")
            n_no_candidate = control_score_summary.get("n_no_candidate")
            if median is None:
                lines.append(
                    f"  (control scores: n={n}, all {n_no_candidate} returned no candidate)"
                )
            else:
                lines.append(
                    f"  (control scores: n={n}, median {median:.1f}, p90 {p90:.1f}, "
                    f"max {cs_max:.1f}, no-candidate {n_no_candidate})"
                )
    if unique_failures:
        items = "; ".join(f"TIC {tic} / {case} (seed {sd})" for tic, sd, case in unique_failures)
        lines.append(f"Items the best archive program recovers that this one misses: {items}")
    if concrete_misses:
        tau_text = f"{concrete_misses[0].tau:.2f}" if concrete_misses[0].tau is not None else "?"
        lines.append(
            f"Specific cases this program misses (its own threshold tau_q={tau_text}; "
            "depth = nominal (Rp/Rs)^2 depth, not the true geometric depth -- grazing "
            "injections can be shallower than this):"
        )
        for miss in concrete_misses:
            depth_text = (
                f"{miss.nominal_depth_ppm:.0f} ppm" if miss.nominal_depth_ppm is not None else "?"
            )
            period_text = f"{miss.true_period_days:.2f} d" if miss.true_period_days else "? d"
            case_text = f"TIC {miss.tic_id} {miss.case} seed {miss.seed}"
            if miss.kind == "below_own_threshold":
                line = (
                    f"- {case_text}: FOUND-BUT-BELOW-THRESHOLD -- score {miss.top_score:.1f} < "
                    f"tau {tau_text} (nominal depth {depth_text}, P={period_text})"
                )
            elif miss.kind == "wrong_period":
                ratio_text = f"{miss.period_ratio:.2f}" if miss.period_ratio is not None else "?"
                recovered_text = (
                    f"{miss.recovered_period_days:.2f} d"
                    if miss.recovered_period_days is not None
                    else "? d"
                )
                line = (
                    f"- {case_text}: WRONG PERIOD -- recovered {recovered_text} vs true "
                    f"{period_text} (ratio {ratio_text}), nominal depth {depth_text}"
                )
            elif miss.kind == "no_candidate":
                line = (
                    f"- {case_text}: NO CANDIDATE returned, nominal depth {depth_text}, "
                    f"P={period_text}"
                )
            else:  # "crashed"
                line = f"- {case_text}: CRASHED in the sandbox, nominal depth {depth_text}"
            if stage_hints:
                hint = MISS_KIND_STAGE_HINT.get(miss.kind)
                if hint is not None:
                    line = f"{line} [likely stage: {hint}]"
            lines.append(line)
    if diagnostic_metadata_notes:
        lines.append("Detector-reported diagnostic metadata from stage3 runs:")
        for note in diagnostic_metadata_notes:
            lines.append(f"- {note}")
    failure_artifacts_block = render_failure_artifacts(failure_artifacts)
    if failure_artifacts_block:
        lines.append(failure_artifacts_block)
    lines.append(f"```python\n{source_text.strip()}\n```")
    return "\n".join(lines)


def build_generation_prompt(
    parent_block: str,
    inspiration_block: str | None,
    archive_digest: str,
    budget_summary: str,
    diverge: bool = False,
    *,
    direction: str | None = None,
) -> tuple[str, str]:
    """FunSearch-style best-shot prompting: programs ordered ascending by fitness (inspiration
    first, parent last -- recency/quality bias goes to the end of the prompt), plus a one-line
    digest of every behavioral niche the archive currently holds. `diverge=True` fires when the
    sampled parent is NOT the top cluster: the sampler deliberately handed out a weaker/different
    lineage, and the instruction makes that intent explicit.

    Returns `(cached_prefix, rest)` instead of one string: `archive_digest` is generation-level
    state rather than per-slot state, unlike `parent_block`/`inspiration_block` (which differ per
    slot by construction). `budget_summary` is ALSO computed once per generation, pre-fan-out (Phase
    1.4, `loop.py::_budget_summary`) -- it reports spend/calls as of generation start, not live,
    so repair-retry continuations within one candidate see the same number as attempt 0. The caller
    puts `cached_prefix` in its own message content block with a `cache_control` breakpoint. It has
    to be the prefix (not any other position) because Anthropic's prompt cache matches on an exact
    prefix up to the breakpoint.

    WHAT THAT BREAKPOINT ACTUALLY BUYS IS CONFIG-DEPENDENT -- this docstring used to state flatly
    that `archive_digest` is "byte-identical across every one of that generation's concurrently
    sampled candidates", i.e. that all slots share one cache entry. That is true only when
    `PromptingConfig.digest_sample_k is None`, which is the field's DEFAULT and is what
    `configs/prompting.phase1_on.yaml` uses. When `digest_sample_k` IS set -- `configs/prompting.yaml`
    (the default config) and `configs/prompting.phase2_track_a_on.yaml` both set it to 5 --
    `loop.py` builds a per-slot `digest_by_slot` entry (a slot-seeded SAMPLE of the archive, Phase
    2.2), so the prefix differs per slot and there is no cross-slot sharing to be had at all. The
    claim expired when per-slot digest sampling was added, not because anything here changed.

    What survives on EVERY config is the within-candidate case: both content blocks are
    byte-identical across a candidate's own repair-retry continuations (the loop appends to the
    conversation, never rebuilds it), so a parse-/validation-failure retry reads them from cache
    instead of rebilling the parent/inspiration source. Do not "simplify" the breakpoint away on
    the reasoning that it is inert: on a no-`digest_sample_k` config it is live, and it feeds
    `cache_read_input_tokens` -> `compare_runs.py`'s `cache_hit_rate` guardrail, which has already
    produced a NO-GO on a real gate.

    `direction` (Phase 2.1, `PromptingConfig.direction_assignment_enabled`,
    llm/directions.py::direction_for): keyword-only, defaulting to None so every existing/test
    call site renders exactly today's prompt unchanged. When supplied, it's rendered as its own
    labeled paragraph in `rest` (per-slot content, never the cached prefix -- a direction differs
    per slot by construction, so putting it in the shared prefix would defeat the cache-sharing
    reasoning above and, worse, would be wrong: the whole point is that slots see DIFFERENT
    directions), placed after `mode_instruction` so the model sees the general
    diverge/non-diverge framing first and the specific axis assignment last, right before it's
    asked to state its hypothesis."""
    mode_instruction = (
        "You were deliberately given a NON-TOP program as your parent: diverge from the "
        "top cluster's approach. Propose a MATERIALLY DIFFERENT detection strategy -- not a "
        "small parameter tweak. Occupy a behavioral niche the archive digest doesn't already "
        "cover, or beat one decisively."
        if diverge
        else "Propose either a structural improvement to the parent program, or a materially "
        "different approach if you believe its strategy has a fundamental limitation. Ideas "
        "from the other program shown (and the archive digest) may be combined with it."
    )

    inspiration_section = f"\n{inspiration_block}\n" if inspiration_block else ""
    direction_section = (
        f"\nAssigned direction for this attempt:\n{direction}\n" if direction else ""
    )

    cached_prefix = f"""\
Archive digest -- behavioral niches already occupied (one line per cluster; avoid re-proposing
an equivalent of one of these unless you can beat it):
{archive_digest}
"""

    rest = f"""\
Programs from the archive (ordered worst to best -- the LAST one is your parent, the primary
program to improve on):
{inspiration_section}
{parent_block}

Remaining budget:
{budget_summary}

{mode_instruction}
{direction_section}
State a clear hypothesis, then write the full detector module.
"""

    return cached_prefix, rest


_HYPOTHESIS_RE = re.compile(r"<hypothesis>(.*?)</hypothesis>", re.DOTALL)
_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)
_APPROACH_RE = re.compile(r"<approach>(.*?)</approach>", re.DOTALL | re.IGNORECASE)


def extract_hypothesis_and_code(text: str) -> tuple[str, str] | None:
    """String-based extraction of the delimited sections -- not JSON, so multi-line Python
    containing quotes/backslashes/f-strings doesn't need escaping. Returns None on malformed
    output (caller does one bounded repair retry, then gives up)."""
    hyp_match = _HYPOTHESIS_RE.search(text)
    code_match = _CODE_BLOCK_RE.search(text)
    if not hyp_match or not code_match:
        return None

    hypothesis = hyp_match.group(1).strip()
    source_code = code_match.group(1).strip()
    if not hypothesis or not source_code:
        return None

    return hypothesis, source_code


def extract_approach(text: str) -> str | None:
    """Raw `<approach>` body, or None when the tag is absent/empty (whitespace-only counts as
    empty). Deliberately a separate function/regex from `extract_hypothesis_and_code`, called
    independently by the caller (`evolution/loop.py`) and never gating the parse-success/repair-
    retry decision: a missing or garbled approach declaration must never invalidate an otherwise-
    good candidate. The raw body is not itself validated against `APPROACH_AXES` here -- that's
    `llm/directions.py::normalize_approach_axis`'s job, kept separate so this function stays a pure
    string extractor."""
    match = _APPROACH_RE.search(text)
    if not match:
        return None
    body = match.group(1).strip()
    return body or None
