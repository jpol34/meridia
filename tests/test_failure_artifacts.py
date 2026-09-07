from __future__ import annotations

import pytest

from meridia.evolution.failure_artifacts import (
    FailureArtifact,
    artifacts_from_rows,
    classify_failure_kind,
    render_failure_artifacts,
)

# Table-driven against the REAL error strings the sandbox actually produces
# (docs/phase1_plan_review.md item A.8):
#   - src/meridia/sandbox/pool.py:344    "sandbox worker died (timed out or crashed)"
#   - src/meridia/sandbox/pool.py:386    "sandbox timed out" / "sandbox exceeded memory limit"
#   - src/meridia/sandbox/runner.py:168  "sandbox timed out"
#   - src/meridia/sandbox/runner.py:180  "sandbox exceeded memory limit"
#   - src/meridia/sandbox/runner.py:192  "sandbox produced no output (crashed)"
#   - src/meridia/evolution/funnel.py:680-681
#       "crash rate 3/5 exceeded max_crash_fraction (0.5); last error: boom"
#   - src/meridia/evolution/funnel.py:842,885,951  "candidate runtime budget exceeded"
_KIND_CASES = [
    pytest.param(
        "rejected_at_stage0",
        "stage0",
        "not a numpy array; blah",
        "static_validation",
        id="stage0-static-validation",
    ),
    pytest.param("rejected_at_stage0", "stage0", None, "static_validation", id="stage0-no-error"),
    pytest.param("rejected_at_stage1", "stage1", "sandbox timed out", "timeout", id="pool-timeout"),
    pytest.param(
        "rejected_at_stage1", "stage1", "sandbox exceeded memory limit", "oom", id="pool-oom"
    ),
    pytest.param(
        "rejected_at_stage1",
        "stage1",
        "crashed on stage1 smoke test: TIC 123/weak/seed0: sandbox timed out",
        "timeout",
        id="runner-timeout-wrapped",
    ),
    pytest.param(
        "rejected_at_stage1",
        "stage1",
        "crashed on stage1 smoke test: TIC 123/weak/seed0: sandbox exceeded memory limit",
        "oom",
        id="runner-oom-wrapped",
    ),
    pytest.param(
        "rejected_at_stage1",
        "stage1",
        "sandbox worker died (timed out or crashed)",
        "crash",
        id="pool-worker-died-is-ambiguous-so-generic-crash",
    ),
    pytest.param(
        "rejected_at_stage1",
        "stage1",
        "sandbox produced no output (crashed)",
        "crash",
        id="runner-no-output-crash",
    ),
    pytest.param(
        "rejected_at_stage3",
        "stage3",
        "crash rate 3/5 exceeded max_crash_fraction (0.5); last error: boom",
        "crash_rate",
        id="crash-rate-exceeded",
    ),
    pytest.param(
        "rejected_at_stage1",
        "stage1",
        "candidate runtime budget exceeded",
        "runtime_budget",
        id="runtime-budget-exceeded",
    ),
    pytest.param(
        "rejected_at_stage2",
        "stage2",
        "crashed on stage2 smoke test: TIC 456/moderate/seed1: ValueError: bad array",
        "crash",
        id="stage2-generic-crash",
    ),
    pytest.param(
        "rejected_at_stage2", "stage2", None, "below_stage2_gate", id="stage2-no-error-is-gate"
    ),
]


@pytest.mark.parametrize("status,stage,error,expected_kind", _KIND_CASES)
def test_classify_failure_kind(status, stage, error, expected_kind):
    assert classify_failure_kind(status, stage, error) == expected_kind


def _row(**overrides) -> dict:
    base = dict(
        id=1,
        generation=3,
        parent_id=None,
        hypothesis="try a matched filter",
        status="rejected_at_stage1",
        stage="stage1",
        error="sandbox timed out",
        stderr=None,
        recall_score=None,
    )
    base.update(overrides)
    return base


def test_artifacts_from_rows_excludes_llm_invalid_output_and_skipped_duplicate():
    rows = [
        _row(id=1, status="llm_invalid_output"),
        _row(id=2, status="skipped_duplicate"),
        _row(id=3, status="rejected_at_stage1"),
    ]
    artifacts = artifacts_from_rows(rows, error_chars=240, stderr_tail_chars=400)
    assert [a.candidate_id for a in artifacts] == [3]


def test_artifacts_from_rows_stderr_tail_takes_the_tail_not_the_head():
    stderr = "x" * 500 + "TAIL_MARKER"
    rows = [_row(stderr=stderr)]
    artifacts = artifacts_from_rows(rows, error_chars=240, stderr_tail_chars=20)
    assert artifacts[0].stderr_tail == stderr[-20:]
    assert artifacts[0].stderr_tail.endswith("TAIL_MARKER")


def test_artifacts_from_rows_stderr_whitespace_is_collapsed():
    rows = [_row(stderr="line one\n\n\tline   two\r\nline three")]
    artifacts = artifacts_from_rows(rows, error_chars=240, stderr_tail_chars=400)
    assert artifacts[0].stderr_tail == "line one line two line three"


def test_artifacts_from_rows_hypothesis_capped_and_first_line_only():
    long_hypothesis = ("a" * 300) + "\nsecond line ignored"
    rows = [_row(hypothesis=long_hypothesis)]
    artifacts = artifacts_from_rows(rows, error_chars=240, stderr_tail_chars=400)
    assert artifacts[0].hypothesis == "a" * 160


def test_artifacts_from_rows_error_capped():
    rows = [_row(error="e" * 500)]
    artifacts = artifacts_from_rows(rows, error_chars=240, stderr_tail_chars=400)
    assert artifacts[0].error == "e" * 240


def test_artifacts_from_rows_below_stage2_gate_carries_recall_score():
    rows = [
        _row(
            id=9,
            status="rejected_at_stage2",
            stage="stage2",
            error=None,
            recall_score=0.12,
        )
    ]
    artifacts = artifacts_from_rows(rows, error_chars=240, stderr_tail_chars=400)
    assert artifacts[0].kind == "below_stage2_gate"
    assert artifacts[0].recall_score == pytest.approx(0.12)


def test_artifacts_from_rows_recall_score_not_carried_for_other_kinds():
    rows = [_row(recall_score=0.9)]  # a timeout row with a stray recall_score value
    artifacts = artifacts_from_rows(rows, error_chars=240, stderr_tail_chars=400)
    assert artifacts[0].kind == "timeout"
    assert artifacts[0].recall_score is None


def test_render_failure_artifacts_empty_renders_nothing():
    assert render_failure_artifacts(None) == ""
    assert render_failure_artifacts([]) == ""


def test_render_failure_artifacts_non_empty_renders_kind_idea_and_error():
    artifact = FailureArtifact(
        candidate_id=57,
        generation=3,
        parent_id=12,
        hypothesis="vectorised matched filter over a duration grid",
        stage="stage1",
        kind="timeout",
        error="crashed on stage1 smoke test: TIC 1234567/weak/seed0: sandbox timed out",
        stderr_tail=None,
        recall_score=None,
    )
    rendered = render_failure_artifacts([artifact])
    assert "Recent failed attempts" in rendered
    assert "candidate 57 (gen 3) TIMEOUT at stage1" in rendered
    assert "vectorised matched filter over a duration grid" in rendered
    assert "sandbox timed out" in rendered


def test_render_failure_artifacts_below_stage2_gate_shows_recall_score():
    artifact = FailureArtifact(
        candidate_id=63,
        generation=3,
        parent_id=None,
        hypothesis=None,
        stage="stage2",
        kind="below_stage2_gate",
        error=None,
        stderr_tail=None,
        recall_score=0.12,
    )
    rendered = render_failure_artifacts([artifact])
    assert "BELOW STAGE2 GATE" in rendered
    assert "dev recall 0.12" in rendered


def test_render_failure_artifacts_includes_stderr_tail_when_present():
    artifact = FailureArtifact(
        candidate_id=61,
        generation=3,
        parent_id=None,
        hypothesis=None,
        stage="stage2",
        kind="crash",
        error="ValueError: array must not contain infs or NaNs",
        stderr_tail="Traceback ... ValueError: array must not contain infs or NaNs",
        recall_score=None,
    )
    rendered = render_failure_artifacts([artifact])
    assert "stderr tail:" in rendered
    assert "ValueError: array must not contain infs or NaNs" in rendered
