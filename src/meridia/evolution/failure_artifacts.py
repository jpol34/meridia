"""Phase 1.3 (docs/phase1_plan_draft.md section 1.3, docs/phase1_plan_review.md A.8): failure
artifacts -- a compact, execution-grounded summary of how *recent rejected siblings* of a shown
parent program failed, rendered into that parent's prompt block so the LLM sees "these attempts to
mutate this program already failed, and how" instead of re-deriving the same dead end (the
OpenEvolve "return execution artifacts" pattern).

Pure functions only (D7): `classify_failure_kind` and `artifacts_from_rows` take plain
dicts/strings and do no I/O, so `scripts/render_prompt_snapshot.py` can replay them offline
against any DB. The store accessor that supplies the rows lives in `evolution/store.py`
(`get_recent_rejected_candidates`); the caller that wires this into the prompt lives in
`evolution/loop.py` (`_GenerationPromptContext.failure_artifacts_by_parent`).

Kind classification is table-driven from the REAL error strings the sandbox actually produces
(docs/phase1_plan_review.md item A.8 -- the plan draft's classifier missed the pool-level ones):

- `sandbox/pool.py:344`  -- "sandbox worker died (timed out or crashed)" (ambiguous by
  construction: the monitor thread kills a worker on EITHER a timeout OR an RSS breach and
  `_handle_dead_worker` also produces this same string for a worker that crashed on its own EOF --
  there is no way to tell which from this string alone, so it classifies as generic "crash", not
  "timeout").
- `sandbox/pool.py:386`  -- "sandbox timed out" / "sandbox exceeded memory limit" (the POOL's own
  monitor-thread timeout/OOM detection -- this is the live path, `evolution/loop.py` always
  constructs a `CandidateWorkerPool`).
- `sandbox/runner.py:168,180` -- the same two strings, produced by the one-shot non-pool path
  (`run_candidate_in_sandbox`, used by `_InlineSandboxPool` when no real pool is supplied, and by
  `cli/main.py::replay_candidate`) -- identical text, so the same substring match covers both
  paths without needing to know which one ran.
- `sandbox/runner.py:192` -- "sandbox produced no output (crashed)" -- no dedicated kind; falls
  through to generic "crash".
- `evolution/funnel.py:680-681` -- "crash rate {a}/{b} exceeded max_crash_fraction (...); last
  error: ..." -- matched on the substring "exceeded max_crash_fraction".
- `evolution/funnel.py:842,885,951` -- "candidate runtime budget exceeded" (verbatim substring).
- stage0 rejections (`candidates.status == "rejected_at_stage0"`) never carry one of the above --
  their `error` is `"; ".join(violations)` from `sandbox/validate.py`, so stage is used instead of
  the error text to classify them as `static_validation`.
- `rejected_at_stage2` with `error is None` is a dev-recall-vs-gate rejection, not an exception --
  classified as `below_stage2_gate`.
- `evolution/property_checks.py::format_property_violations` -- "property check failed: ..." --
  matched on the substring "property check failed" (Phase 3 item 3.2: constant-score/time-shift/
  determinism checks run cheaply at stage1). Prepended FIRST in `_ERROR_KIND_MATCHERS` since it's
  the most specific string here and, unlike the others, is produced entirely by this codebase (not
  the sandbox), so there's no ambiguity worth deprioritizing it for.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

FailureKind = Literal[
    "static_validation",
    "timeout",
    "oom",
    "runtime_budget",
    "crash_rate",
    "crash",
    "below_stage2_gate",
    "property_violation",
]

# Statuses that never get a failure artifact: `llm_invalid_output` (never reached the sandbox at
# all -- the LLM's reply didn't parse) and `skipped_duplicate` (matched an already-tried
# candidate's source, so its "failure" is bookkeeping, not a mutation attempt). Both are pure
# noise for "don't repeat this mistake" feedback.
_EXCLUDED_STATUSES = frozenset({"llm_invalid_output", "skipped_duplicate"})

# Ordered substring matches against `candidate_metrics.error`, most-specific first (crash_rate's
# and runtime_budget's error strings don't overlap with the sandbox-level ones, but check them
# first anyway in case a future error string composes them). See module docstring for the exact
# source lines each string comes from.
_ERROR_KIND_MATCHERS: list[tuple[str, FailureKind]] = [
    ("property check failed", "property_violation"),
    ("exceeded max_crash_fraction", "crash_rate"),
    ("candidate runtime budget exceeded", "runtime_budget"),
    ("sandbox timed out", "timeout"),
    ("sandbox exceeded memory limit", "oom"),
]

_HYPOTHESIS_CAP_CHARS = 160

# Phase 4.2: `stderr_tail` used to forward whatever the candidate subprocess printed to stderr,
# verbatim, into the NEXT generation's prompt (see `render_failure_artifacts` below) -- a real
# prompt-injection-into-the-LLM-context channel, structurally at odds with this project's "never
# expose raw evaluation/injection code to the LLM" mandate. Combined with any file-read capability
# a candidate has (worker.py's read-allowed file-access policy, or the separately-documented,
# still-accepted `typing.sys.modules["_io"].open` residual -- see sandbox/validate.py's module
# docstring), a candidate could read forbidden source and print() it to stderr, which would then be
# echoed straight into the next generation's prompt.
#
# Fix, scoped deliberately narrow: only pass stderr through if it actually LOOKS like a Python
# traceback/exception -- the genuine "help the LLM debug a real crash" use case this field exists
# for (see docs/phase1_plan_draft.md section 1.3) -- anything else is replaced with a short,
# generic marker. This preserves real crash-debugging value while closing the arbitrary-print
# exfiltration channel; it does not attempt to detect a *disguised* traceback (e.g. suspicious text
# formatted to merely resemble one), which is out of scope for this pass.
#
# Code review regression (Phase 4.2): the original version of this check only tested
# `collapsed_stderr.startswith(_TRACEBACK_HEADER)` and never validated anything after it, so a
# candidate could smuggle arbitrary content by simply prefixing the exact header string, e.g.
# `print("Traceback (most recent call last):\n" + secret_payload, file=sys.stderr)` -- a much
# cruder bypass than "disguising" a fake traceback, since it needs the real header, verbatim, with
# nothing else looking traceback-like about the payload. Fixed by requiring the rest of the content
# to actually have real-traceback SHAPE: after the header, at least one `File "...", line N, in
# <name>` frame line, and a final non-empty line that looks like an exception type[: message] line.
# This must run on the RAW (pre-whitespace-collapse) stderr, not the already-collapsed text --
# `_tail_stderr` used to collapse first and check second, which destroys the newline-delimited
# frame/exception-line structure being validated here before this function ever sees it.
_TRACEBACK_HEADER = "Traceback (most recent call last):"
# A real traceback frame line, e.g. `  File "candidate.py", line 12, in detect` (worker.py itself
# never prints one -- see `_run_detection`'s blanket `except Exception` -- but this stays realistic
# to Python's own `traceback` module output, the shape any genuine library-printed traceback would
# take too).
_FRAME_LINE_RE = re.compile(r'File "[^"\n]+", line \d+, in \S+')
# The final line of a real traceback: an exception type name (dotted attribute access allowed,
# e.g. `numpy.linalg.LinAlgError`), optionally followed by ": <message>". Deliberately broader than
# `_EXCEPTION_LINE_RE` below (no required Error/Exception/Warning suffix) -- by the time this is
# checked, the header + a real frame line have already been confirmed, so the false-positive risk
# a bare short line would otherwise carry doesn't apply here.
_TRACEBACK_FINAL_LINE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*(?::.*)?$")
# A short, single-line exception summary with NO header/frames at all -- e.g. "ValueError: array
# must not contain infs or NaNs" -- the other real shape stderr commonly takes here (worker.py's
# own uncaught-exception handling mostly returns these via the `error` field rather than printing
# to stderr, but library-level warnings/exceptions printed directly can still take this shape).
# Capped at a generous length so an attacker can't smuggle a long exfiltration payload merely by
# prefixing it with "Error: " -- kept narrow (must end in Error/Exception/Warning) since, unlike
# the traceback-final-line case above, there's no preceding header+frame to rule out false
# positives on ordinary short text.
_EXCEPTION_LINE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning)\b(?::.*)?$")
_MAX_BARE_EXCEPTION_LINE_CHARS = 200
_SUPPRESSED_STDERR_MARKER = "[stderr output suppressed - not a standard traceback]"


def _looks_like_traceback(stderr: str) -> bool:
    """Takes the RAW stderr (before whitespace-collapsing) so line boundaries are still intact --
    the traceback-shape check below depends on them."""
    if stderr.startswith(_TRACEBACK_HEADER):
        body_lines = [line.strip() for line in stderr.splitlines()[1:] if line.strip()]
        if not body_lines:
            return False  # header with nothing after it -- the bare-prefix bypass this fixes
        has_frame = any(_FRAME_LINE_RE.search(line) for line in body_lines)
        if not has_frame:
            return False
        return _TRACEBACK_FINAL_LINE_RE.match(body_lines[-1]) is not None
    stripped = stderr.strip()
    if (
        len(stripped) <= _MAX_BARE_EXCEPTION_LINE_CHARS
        and _EXCEPTION_LINE_RE.match(stripped) is not None
    ):
        return True
    return False


def classify_failure_kind(status: str, stage: str, error: str | None) -> FailureKind:
    """Pure function on `(status, stage, error)` -- no I/O, table-driven against the real sandbox
    error strings (see module docstring). `status` is accepted for symmetry with the plan's
    signature and as a future extension point; today `stage`/`error` alone determine the kind."""
    del status  # not needed today; kept in the signature per the plan (future extension point)
    if stage == "stage0":
        return "static_validation"
    if error is None:
        if stage == "stage2":
            return "below_stage2_gate"
        return "crash"  # defensive: a non-stage0/stage2 rejection with no error is unexpected
    for substring, kind in _ERROR_KIND_MATCHERS:
        if substring in error:
            return kind
    return "crash"


@dataclass(frozen=True)
class FailureArtifact:
    candidate_id: int
    generation: int
    parent_id: int | None
    hypothesis: str | None  # first line, capped ~160 chars -- the *idea* that failed
    stage: str
    kind: FailureKind
    error: str | None  # capped at `error_chars` (default 240)
    stderr_tail: (
        str | None
    )  # last `stderr_tail_chars` (default 400) of stderr, whitespace-collapsed
    recall_score: float | None  # only populated for kind == "below_stage2_gate"


def _cap_hypothesis(hypothesis: str | None) -> str | None:
    if not hypothesis:
        return None
    first_line = hypothesis.strip().splitlines()[0] if hypothesis.strip() else ""
    if not first_line:
        return None
    return first_line[:_HYPOTHESIS_CAP_CHARS]


def _collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _cap_error(error: str | None, error_chars: int) -> str | None:
    if not error:
        return None
    return error[:error_chars]


def _tail_stderr(stderr: str | None, stderr_tail_chars: int) -> str | None:
    if not stderr:
        return None
    # Shape-check the RAW text first -- `_looks_like_traceback` needs real newlines to tell a
    # header line from a frame line from the final exception line. Collapsing before checking
    # would erase exactly the structure being validated.
    if not _looks_like_traceback(stderr):
        return _SUPPRESSED_STDERR_MARKER
    collapsed = _collapse_whitespace(stderr)
    if not collapsed:
        return None
    return collapsed[-stderr_tail_chars:] if stderr_tail_chars > 0 else ""


def artifacts_from_rows(
    rows: list[dict], *, error_chars: int = 240, stderr_tail_chars: int = 400
) -> list[FailureArtifact]:
    """Converts raw rows (shape: `id, generation, parent_id, hypothesis, status, stage, error,
    stderr, recall_score` -- see `store.py::get_recent_rejected_candidates`) into
    `FailureArtifact`s, in the same order the rows arrived (the store accessor already orders
    newest-first). Rows whose `status` is `llm_invalid_output`/`skipped_duplicate` are dropped --
    defensive here even though the store query already excludes them via its `status LIKE
    'rejected_at_%'` filter, so this function is correct against any row source, not just the
    store's own query."""
    artifacts = []
    for row in rows:
        status = row.get("status") or ""
        if status in _EXCLUDED_STATUSES:
            continue
        stage = row.get("stage") or ""
        error = row.get("error")
        kind = classify_failure_kind(status, stage, error)
        artifacts.append(
            FailureArtifact(
                candidate_id=row["id"],
                generation=row["generation"],
                parent_id=row.get("parent_id"),
                hypothesis=_cap_hypothesis(row.get("hypothesis")),
                stage=stage,
                kind=kind,
                error=_cap_error(error, error_chars),
                stderr_tail=_tail_stderr(row.get("stderr"), stderr_tail_chars),
                recall_score=row.get("recall_score") if kind == "below_stage2_gate" else None,
            )
        )
    return artifacts


_KIND_LABELS: dict[str, str] = {
    "static_validation": "STATIC VALIDATION FAILURE",
    "timeout": "TIMEOUT",
    "oom": "OUT OF MEMORY",
    "runtime_budget": "RUNTIME BUDGET EXCEEDED",
    "crash_rate": "CRASH RATE EXCEEDED",
    "crash": "CRASH",
    "below_stage2_gate": "BELOW STAGE2 GATE",
    "property_violation": "PROPERTY CHECK FAILED",
}


def render_failure_artifacts(artifacts: list[FailureArtifact] | None) -> str:
    """Renders a "recent failed attempts" block, one line (plus optional error/stderr-tail
    continuation lines) per artifact. `None`/`[]` renders the empty string (back-compat: a caller
    that skips appending an empty string sees no change to its output)."""
    if not artifacts:
        return ""
    lines = ["Recent failed attempts that started from this program (don't repeat these mistakes):"]
    for artifact in artifacts:
        label = _KIND_LABELS.get(artifact.kind, artifact.kind.upper())
        stage_part = f" at {artifact.stage}" if artifact.kind != "static_validation" else ""
        idea_part = f' -- idea: "{artifact.hypothesis}"' if artifact.hypothesis else ""
        header = f"- candidate {artifact.candidate_id} (gen {artifact.generation}) {label}{stage_part}{idea_part}"
        if artifact.kind == "below_stage2_gate" and artifact.recall_score is not None:
            header += f": dev recall {artifact.recall_score:.2f}"
        lines.append(header)
        if artifact.error:
            lines.append(f"  error: {artifact.error}")
        if artifact.stderr_tail:
            lines.append(f"  stderr tail: {artifact.stderr_tail}")
    return "\n".join(lines)
