from __future__ import annotations

from transitforge.llm.prompts import build_program_block


def test_build_program_block_includes_fpr_gate_note_when_provided():
    block = build_program_block(
        "PARENT program",
        "DETECTOR = None",
        "an idea",
        0.459,
        None,
        None,
        fpr_gate_note="this idea was blocked from becoming champion for X reason.",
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
