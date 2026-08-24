from __future__ import annotations

import pytest

from transitforge.evolution.state import (
    CandidateState,
    InvalidStateTransition,
    assert_valid_transition,
    derive_state_from_status,
    effective_state,
)


@pytest.mark.parametrize(
    "raw_status,expected_state,expected_stage",
    [
        ("pending", CandidateState.PENDING, None),
        ("llm_invalid_output", CandidateState.LLM_INVALID_OUTPUT, None),
        ("skipped_duplicate", CandidateState.SKIPPED_DUPLICATE, None),
        ("reference", CandidateState.REFERENCE, None),
        ("stage0", CandidateState.PASSED, "stage0"),
        ("stage1", CandidateState.PASSED, "stage1"),
        ("stage2", CandidateState.PASSED, "stage2"),
        ("stage3", CandidateState.PASSED, "stage3"),
        ("rejected_at_stage0", CandidateState.REJECTED, "stage0"),
        ("rejected_at_stage1", CandidateState.REJECTED, "stage1"),
        ("rejected_at_stage2", CandidateState.REJECTED, "stage2"),
        ("rejected_at_stage3", CandidateState.REJECTED, "stage3"),
    ],
)
def test_derive_state_from_status(raw_status, expected_state, expected_stage):
    state, stage = derive_state_from_status(raw_status)
    assert state == expected_state
    assert stage == expected_stage


def test_derive_state_from_status_never_returns_evaluating():
    for raw_status in ("pending", "stage1", "rejected_at_stage2", "reference"):
        state, _ = derive_state_from_status(raw_status)
        assert state != CandidateState.EVALUATING


def test_derive_state_from_status_unrecognized_raises():
    with pytest.raises(ValueError):
        derive_state_from_status("some_future_status")


def test_effective_state_infers_evaluating_when_pending_with_activity():
    state, stage = effective_state("pending", has_evaluation_activity=True)
    assert state == CandidateState.EVALUATING
    assert stage is None


def test_effective_state_stays_pending_without_activity():
    state, _ = effective_state("pending", has_evaluation_activity=False)
    assert state == CandidateState.PENDING


def test_effective_state_ignores_activity_flag_for_terminal_status():
    state, _ = effective_state("stage3", has_evaluation_activity=True)
    assert state == CandidateState.PASSED


@pytest.mark.parametrize(
    "from_state,to_state",
    [
        (CandidateState.PENDING, CandidateState.EVALUATING),
        (CandidateState.PENDING, CandidateState.REJECTED),
        (CandidateState.PENDING, CandidateState.PASSED),
        (CandidateState.EVALUATING, CandidateState.REJECTED),
        (CandidateState.EVALUATING, CandidateState.PASSED),
    ],
)
def test_valid_transitions_do_not_raise(from_state, to_state):
    assert_valid_transition(from_state, to_state)


@pytest.mark.parametrize(
    "from_state,to_state",
    [
        (CandidateState.REJECTED, CandidateState.PASSED),
        (CandidateState.PASSED, CandidateState.PENDING),
        (CandidateState.LLM_INVALID_OUTPUT, CandidateState.EVALUATING),
        (CandidateState.EVALUATING, CandidateState.PENDING),
        (CandidateState.PENDING, CandidateState.LLM_INVALID_OUTPUT),
    ],
)
def test_invalid_transitions_raise(from_state, to_state):
    with pytest.raises(InvalidStateTransition):
        assert_valid_transition(from_state, to_state)
