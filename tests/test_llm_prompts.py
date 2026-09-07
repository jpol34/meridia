from __future__ import annotations

import re

from meridia.llm.prompts import (
    DOMAIN_SCIENCE_BLOCK,
    SYSTEM_PROMPT,
    build_generation_prompt,
    build_program_block,
    build_system_prompt,
    build_validation_repair_message,
)
from meridia.sandbox.validate import ALLOWED_IMPORT_ROOTS, STDLIB_DENYLIST, THIRD_PARTY_ALLOWED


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


# --- 1.5: build_system_prompt / DOMAIN_SCIENCE_BLOCK -----------------------------------------


def test_build_system_prompt_false_is_byte_identical_to_system_prompt():
    assert build_system_prompt(False) == SYSTEM_PROMPT
    assert build_system_prompt() == SYSTEM_PROMPT


def test_build_system_prompt_true_appends_domain_science_block():
    full = build_system_prompt(True)
    assert full.startswith(SYSTEM_PROMPT)
    assert DOMAIN_SCIENCE_BLOCK in full
    assert full == SYSTEM_PROMPT + "\n" + DOMAIN_SCIENCE_BLOCK


def test_domain_science_block_is_within_rough_token_budget():
    # Crude token proxy (no real tokenizer call in a unit test): ~3.5 chars/token is a standard
    # rough-of-thumb for English/code-mixed text. Guards against uncontrolled content creep;
    # the plan's target is ~1,200-1,800 tokens, hard ceiling ~2,000.
    approx_tokens = len(DOMAIN_SCIENCE_BLOCK) / 3.5
    assert approx_tokens < 2000, f"DOMAIN_SCIENCE_BLOCK ~{approx_tokens:.0f} tokens, expected <2000"


# --- 1.5.3: allowlist-sentence <-> validate.py consistency ------------------------------------

# Modules the SYSTEM_PROMPT sentence names explicitly as ALLOWED or DENIED. Kept here (not parsed
# out of the prose) so this test fails loudly -- rather than silently passing -- the moment either
# the sentence's wording or this list drifts from the other.
_SENTENCE_NAMES_ALLOWED = {
    "numpy",
    "scipy",
    "astropy",
    "sklearn",
    "pandas",
    "meridia",
    "math",
    "itertools",
    "collections",
    "functools",
    "dataclasses",
    "typing",
    "time",
    "random",
    "heapq",
    "statistics",
    "bisect",
    "enum",
    "warnings",
    "array",
}
_SENTENCE_NAMES_DENIED = {
    "os",
    "sys",
    "subprocess",
    "socket",
    "shutil",
    "pathlib",
    "io",
    "urllib",
    "pickle",
    "threading",
    "multiprocessing",
}


def test_allowlist_sentence_matches_validate_py():
    for name in _SENTENCE_NAMES_ALLOWED:
        assert name in ALLOWED_IMPORT_ROOTS, (
            f"SYSTEM_PROMPT names {name!r} as allowed but it is not in "
            "sandbox.validate.ALLOWED_IMPORT_ROOTS"
        )
    for name in _SENTENCE_NAMES_DENIED:
        assert name in STDLIB_DENYLIST, (
            f"SYSTEM_PROMPT names {name!r} as denied but it is not in "
            "sandbox.validate.STDLIB_DENYLIST"
        )
        assert name not in ALLOWED_IMPORT_ROOTS

    # The named third-party libraries are literally covered by THIRD_PARTY_ALLOWED (not merely
    # importable stdlib roots of the same name).
    for name in ("numpy", "scipy", "astropy", "sklearn", "pandas", "meridia"):
        assert name in THIRD_PARTY_ALLOWED

    # Every named-allowed module is actually named in the sentence text, and vice versa for a
    # representative sample -- catches a copy/paste edit that changes the prose but not this list.
    for name in _SENTENCE_NAMES_ALLOWED - {"meridia"}:
        assert name in SYSTEM_PROMPT
    for name in _SENTENCE_NAMES_DENIED:
        assert name in SYSTEM_PROMPT


# --- 1.5.4: TLS tripwire -----------------------------------------------------------------------

# Corrected per docs/phase1_plan_review.md item A.4: the draft's chi-landscape regex was missing
# the letter 's' and so never matched "chi-squared landscape"; this version matches across up to
# 12 intervening characters instead of a tight character class. `trapezoid` and
# `flat[\s-]*model` are added because tls_like.py's actual delta over BLS is a "smoothed-trapezoid
# ... Delta-chi-squared against a flat model" (tls_like.py's own module docstring).
_TLS_TRIPWIRE = [
    re.compile(r"\bTLS\b", re.IGNORECASE),
    re.compile(r"transit[\s-]*least[\s-]*squares", re.IGNORECASE),
    re.compile(r"limb[\s_-]*darken", re.IGNORECASE),
    re.compile(r"\bClaret\b", re.IGNORECASE),
    re.compile(r"Mandel", re.IGNORECASE),
    re.compile(r"\bAgol\b", re.IGNORECASE),
    re.compile(r"quadratic[\s-]+limb", re.IGNORECASE),
    re.compile(r"smoothstep", re.IGNORECASE),
    re.compile(r"rounded[\s-]+shoulders", re.IGNORECASE),
    re.compile(r"\bHippke\b", re.IGNORECASE),
    re.compile(r"(chi|χ)[^\n]{0,12}(landscape|surface)", re.IGNORECASE),
    re.compile(r"template[\s-]*(fit|refit|bank)", re.IGNORECASE),
    re.compile(r"trapezoid", re.IGNORECASE),
    re.compile(r"flat[\s-]*model", re.IGNORECASE),
]


def _assert_clean(text: str, label: str) -> None:
    for pattern in _TLS_TRIPWIRE:
        match = pattern.search(text)
        assert match is None, (
            f"{label} matched forbidden TLS-vocabulary pattern {pattern.pattern!r}: {match.group(0)!r}"
        )


def test_prompt_scaffolding_never_names_tls():
    _assert_clean(build_system_prompt(True), "build_system_prompt(True)")
    _assert_clean(build_system_prompt(False), "build_system_prompt(False)")
    _assert_clean(DOMAIN_SCIENCE_BLOCK, "DOMAIN_SCIENCE_BLOCK")
    _assert_clean(
        build_validation_repair_message(["some placeholder violation"]),
        "build_validation_repair_message",
    )
    _assert_clean(
        build_program_block("PARENT", "DETECTOR = None", "an idea", 0.0, None, None),
        "build_program_block (no gate note)",
    )
    _assert_clean(
        build_program_block(
            "PARENT",
            "DETECTOR = None",
            "an idea",
            0.0,
            None,
            None,
            pauc_gate_note="was gated at insertion",
        ),
        "build_program_block (with gate note)",
    )
    for diverge in (False, True):
        cached_prefix, rest = build_generation_prompt(
            "PARENT",
            "",
            "- F=0.0",
            "$0",
            diverge=diverge,
        )
        _assert_clean(cached_prefix, f"build_generation_prompt cached_prefix (diverge={diverge})")
        _assert_clean(rest, f"build_generation_prompt rest (diverge={diverge})")


def test_domain_science_block_has_load_bearing_anchors():
    """Positive control for the tripwire test: proves a future rewording that guts the content
    is also caught. Restricted to phrases confirmed against the source paper
    (docs/phase1_plan_review.md item A.3) -- NOT the exact 0.88 ratio or `dof = N - 1` (the
    correct dof is N, and that veto isn't literature-sourced precisely enough to freeze)."""
    assert "single-event" in DOMAIN_SCIENCE_BLOCK
    assert "p < 0.01" in DOMAIN_SCIENCE_BLOCK
    assert "Robnik" in DOMAIN_SCIENCE_BLOCK
    assert "N = 1" in DOMAIN_SCIENCE_BLOCK
