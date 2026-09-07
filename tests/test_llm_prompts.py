from __future__ import annotations

from meridia.llm.prompts import build_program_block


def test_build_program_block_includes_pauc_gate_note_when_provided():
    block = build_program_block(
        "PARENT program",
        "DETECTOR = None",
        "an idea",
        0.459,
        None,
        None,
        pauc_gate_note="this idea was blocked from becoming champion for X reason.",
    )
    assert "NOTE: this idea was blocked from becoming champion for X reason." in block


def test_build_program_block_omits_note_when_absent():
    block = build_program_block(
        "PARENT program",
        "DETECTOR = None",
        "an idea",
        0.3,
        None,
        None,
    )
    assert "NOTE:" not in block


def test_build_program_block_fitness_line_wording_does_not_mention_false_positive_rate():
    """Phase 1.2 (docs/phase1_plan_draft.md section 1.2): the fitness line's parenthetical was
    reworded away from 'recall at matched false-positive rate' -- wording that invites confusion
    with pAUC, the new score-contrast metric this PR adds visibility for."""
    block = build_program_block("PARENT program", "DETECTOR = None", "an idea", 0.3, None, None)
    assert "false-positive rate" not in block
    assert "F(q) -- thresholded weak/moderate recall at own tau_q" in block


def test_build_program_block_pauc_tau_line_present_when_both_supplied():
    block = build_program_block(
        "PARENT program",
        "DETECTOR = None",
        "an idea",
        0.3,
        None,
        None,
        pauc=0.312,
        tau=12.31,
        q=0.10,
    )
    assert "Score-contrast pAUC(q=0.10): 0.312" in block
    assert "chance floor 0.05" in block
    assert "perfect 1.00" in block
    assert "tau_q = 12.31" in block


def test_build_program_block_pauc_tau_line_absent_when_either_missing():
    """Back-compat: omitting pauc/tau (the default) renders nothing new -- existing callers/tests
    are unaffected."""
    block_neither = build_program_block(
        "PARENT program", "DETECTOR = None", "an idea", 0.3, None, None
    )
    assert "Score-contrast pAUC" not in block_neither
    assert "own detection threshold tau_q" not in block_neither

    block_pauc_only = build_program_block(
        "PARENT program", "DETECTOR = None", "an idea", 0.3, None, None, pauc=0.5
    )
    assert "Score-contrast pAUC" not in block_pauc_only

    block_tau_only = build_program_block(
        "PARENT program", "DETECTOR = None", "an idea", 0.3, None, None, tau=10.0
    )
    assert "own detection threshold tau_q" not in block_tau_only


def test_build_program_block_control_summary_renders_alongside_pauc_tau():
    block = build_program_block(
        "PARENT program",
        "DETECTOR = None",
        "an idea",
        0.3,
        None,
        None,
        pauc=0.312,
        tau=12.31,
        q=0.10,
        control_score_summary={
            "n": 368,
            "median": 8.1,
            "p90": 12.3,
            "max": 15.0,
            "n_no_candidate": 4,
        },
    )
    assert "control scores: n=368, median 8.1, p90 12.3, max 15.0" in block
    assert "no-candidate 4" in block


def test_build_program_block_control_summary_ignored_without_pauc_tau():
    """A control_score_summary supplied without pauc/tau must not render on its own -- the
    summary line is only meaningful alongside the pauc/tau line it annotates."""
    block = build_program_block(
        "PARENT program",
        "DETECTOR = None",
        "an idea",
        0.3,
        None,
        None,
        control_score_summary={"n": 10, "median": 1.0, "p90": 2.0, "max": 3.0, "n_no_candidate": 0},
    )
    assert "control scores" not in block
