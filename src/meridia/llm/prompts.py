from __future__ import annotations

import re

SYSTEM_PROMPT = """\
You are an algorithm researcher improving a transit-detection pipeline for TESS light curves.

You must respond with exactly this format, nothing else:

<hypothesis>
One or two sentences: what you think is wrong with the current approach, and what you're
changing.
</hypothesis>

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
- You may only import from: numpy, scipy (and its submodules), astropy (and its submodules,
  e.g. astropy.timeseries, astropy.stats), sklearn (and its submodules), pandas, math,
  itertools, collections, functools, dataclasses, typing, time, and
  meridia.detectors.base. Any other import (including os, sys, subprocess, socket,
  shutil, pathlib, io, requests, urllib), or any use of
  open/eval/exec/__import__/compile/getattr(..., "__...__"), will cause your candidate to be
  rejected before it ever runs. Use `time.perf_counter()` to measure `runtime_seconds`.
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
- Do not add explanatory prose outside the <hypothesis> tag and the code block.
"""

_REPAIR_SUFFIX = """
Your previous response could not be parsed. Reply again with EXACTLY the format:
<hypothesis>...</hypothesis> followed by a single ```python ... ``` fenced code block, and
nothing else.
"""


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
followed by a single ```python ... ``` fenced code block, and nothing else. Remove any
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
    rendered only alongside the pauc/tau line (never on its own)."""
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
    lines.append(f"```python\n{source_text.strip()}\n```")
    return "\n".join(lines)


def build_generation_prompt(
    parent_block: str,
    inspiration_block: str | None,
    archive_digest: str,
    budget_summary: str,
    diverge: bool = False,
) -> tuple[str, str]:
    """FunSearch-style best-shot prompting: programs ordered ascending by fitness (inspiration
    first, parent last -- recency/quality bias goes to the end of the prompt), plus a one-line
    digest of every behavioral niche the archive currently holds. `diverge=True` fires when the
    sampled parent is NOT the top cluster: the sampler deliberately handed out a weaker/different
    lineage, and the instruction makes that intent explicit.

    Returns `(cached_prefix, rest)` instead of one string: `archive_digest` is computed once per
    generation and is byte-identical across every one of that generation's concurrently-sampled
    candidates (see `loop.py::_evaluate_one_candidate`), unlike `parent_block`/`inspiration_block`
    (differ per slot). `budget_summary` is ALSO computed once per generation, pre-fan-out (Phase
    1.4, `loop.py::_budget_summary`) -- it reports spend/calls as of generation start, not live,
    so repair-retry continuations within one candidate see the same number as attempt 0. The
    caller puts `cached_prefix`
    in its own message content block with a `cache_control` breakpoint so those concurrent
    candidates -- and a candidate's own repair-retry continuations -- can share a cache read on it
    instead of reprocessing it from scratch every call. It has to be the prefix (not any other
    position) because Anthropic's prompt cache matches on an exact prefix up to the breakpoint."""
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

State a clear hypothesis, then write the full detector module.
"""

    return cached_prefix, rest


_HYPOTHESIS_RE = re.compile(r"<hypothesis>(.*?)</hypothesis>", re.DOTALL)
_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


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
