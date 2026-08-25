"""Formal candidate state model layered on top of the raw `candidates.status` string.

`candidates.status` is written exactly twice per candidate's normal lifecycle: `"pending"` at
`insert_candidate` (or a terminal value directly, for the `llm_invalid_output`/`skipped_duplicate`
insert-time short-circuits), then a single terminal write at `update_candidate_status` when the
funnel finishes. It never changes in between -- there is no "currently evaluating" signal encoded
in `status` itself. `derive_state_from_status` only parses what the string can actually express;
`effective_state` layers in the `EVALUATING` inference from `evaluation_events` presence, which is
the only way to detect a candidate that's mid-funnel.
"""

from __future__ import annotations

from enum import Enum


class CandidateState(Enum):
    PENDING = "pending"
    EVALUATING = "evaluating"
    REJECTED = "rejected"
    PASSED = "passed"
    LLM_INVALID_OUTPUT = "llm_invalid_output"
    SKIPPED_DUPLICATE = "skipped_duplicate"
    REFERENCE = "reference"


_TERMINAL_STATES = {
    CandidateState.REJECTED,
    CandidateState.PASSED,
    CandidateState.LLM_INVALID_OUTPUT,
    CandidateState.SKIPPED_DUPLICATE,
    CandidateState.REFERENCE,
}

# Valid `state_events` transitions. EVALUATING is reachable only via synthesis (see
# `effective_state`), never written to `state_events` directly -- see module docstring.
_VALID_TRANSITIONS: dict[CandidateState, set[CandidateState]] = {
    CandidateState.PENDING: {
        CandidateState.EVALUATING,
        CandidateState.REJECTED,
        CandidateState.PASSED,
    },
    CandidateState.EVALUATING: {
        CandidateState.REJECTED,
        CandidateState.PASSED,
    },
}


class InvalidStateTransition(ValueError):
    pass


def assert_valid_transition(from_state: CandidateState, to_state: CandidateState) -> None:
    """Raise `InvalidStateTransition` unless `from_state -> to_state` is a legal candidate
    lifecycle transition. Terminal states have no outgoing transitions; a state inserted directly
    at a terminal value (llm_invalid_output/skipped_duplicate/reference) has no `from_state` at
    all and is not checked here."""
    if from_state in _TERMINAL_STATES:
        raise InvalidStateTransition(f"{from_state} is terminal, cannot transition to {to_state}")
    allowed = _VALID_TRANSITIONS.get(from_state, set())
    if to_state not in allowed:
        raise InvalidStateTransition(f"{from_state} -> {to_state} is not a valid transition")


def derive_state_from_status(raw_status: str) -> tuple[CandidateState, str | None]:
    """Parse the existing `candidates.status` string convention. Returns
    `(state, stage_or_none)`. Never returns EVALUATING -- `status` alone cannot encode it; use
    `effective_state` for display/animation purposes."""
    if raw_status == "pending":
        return CandidateState.PENDING, None
    if raw_status == "llm_invalid_output":
        return CandidateState.LLM_INVALID_OUTPUT, None
    if raw_status == "skipped_duplicate":
        return CandidateState.SKIPPED_DUPLICATE, None
    if raw_status == "reference":
        return CandidateState.REFERENCE, None
    if raw_status.startswith("rejected_at_"):
        return CandidateState.REJECTED, raw_status.removeprefix("rejected_at_")
    if raw_status in ("stage0", "stage1", "stage2", "stage3"):
        return CandidateState.PASSED, raw_status
    raise ValueError(f"unrecognized candidate status: {raw_status!r}")


def effective_state(
    raw_status: str, has_evaluation_activity: bool
) -> tuple[CandidateState, str | None]:
    """The state to actually display/animate: infers EVALUATING for a still-`pending` candidate
    that has at least one `evaluation_events` row, since `status` itself can't express that."""
    if raw_status == "pending" and has_evaluation_activity:
        return CandidateState.EVALUATING, None
    return derive_state_from_status(raw_status)
