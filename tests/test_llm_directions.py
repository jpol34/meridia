"""Tests for llm/directions.py (Phase 2.1, docs/ROADMAP.md Track A) -- deterministic rotation
distinctness, contrarian firing/content, and a content tripwire against the same excluded-
reference-detector vocabulary tests/test_llm_prompts.py already guards (docs/ENDPOINT.md's
quarantine, D2 in ~/.claude/plans/llm-mutation-loop-improvements.md)."""

from __future__ import annotations

import re

from meridia.llm.directions import (
    APPROACH_AXES,
    DIRECTION_POOL,
    DIRECTION_POOL_AXES,
    UNSPECIFIED_AXIS,
    direction_for,
    normalize_approach_axis,
)

# Subset of tests/test_llm_prompts.py's _TLS_TRIPWIRE: the vocabulary that actually identifies the
# excluded reference detector's technique (limb-darkened profile, chi-squared-landscape
# significance, named authors/methods it's drawn from). Deliberately NARROWER than that list --
# generic algorithmic vocabulary this plan's own axis names use ("template-bank", "trapezoid") is
# allowed here; what's forbidden is the SPECIFIC technique-identifying language, same distinction
# D2 draws between "technique" (forbidden) and a generic shape/grid vocabulary (not forbidden).
_QUARANTINE_TRIPWIRE = [
    re.compile(r"\bTLS\b", re.IGNORECASE),
    re.compile(r"transit[\s-]*least[\s-]*squares", re.IGNORECASE),
    re.compile(r"limb[\s_-]*darken", re.IGNORECASE),
    re.compile(r"\bClaret\b", re.IGNORECASE),
    re.compile(r"Mandel", re.IGNORECASE),
    re.compile(r"\bAgol\b", re.IGNORECASE),
    re.compile(r"smoothstep", re.IGNORECASE),
    re.compile(r"rounded[\s-]+shoulders", re.IGNORECASE),
    re.compile(r"\bHippke\b", re.IGNORECASE),
    re.compile(r"(chi|χ)[^\n]{0,12}(landscape|surface)", re.IGNORECASE),
    re.compile(r"flat[\s-]*model", re.IGNORECASE),
]


def test_direction_pool_has_at_least_eight_entries_covering_five_named_axes():
    assert len(DIRECTION_POOL) >= 8
    axes = {entry.split("--", 1)[0].strip() for entry in DIRECTION_POOL}
    assert axes == {
        "AXIS: whitening",
        "AXIS: template-bank",
        "AXIS: combination-statistic",
        "AXIS: per-event-veto",
        "AXIS: calibration",
    }


def test_direction_pool_entries_are_never_forbidden_quarantine_vocabulary():
    for entry in DIRECTION_POOL:
        for pattern in _QUARANTINE_TRIPWIRE:
            match = pattern.search(entry)
            assert match is None, (
                f"DIRECTION_POOL entry matched forbidden vocabulary {pattern.pattern!r}: "
                f"{match.group(0)!r}\n{entry}"
            )


def test_rotation_gives_every_slot_a_distinct_direction_at_population_le_pool_size():
    """The core Phase 2 guarantee: at population <= len(DIRECTION_POOL) (true of every population
    this project actually runs, 3-8), every slot in one generation gets a DISTINCT direction --
    not a probabilistic property, guaranteed by the rotation being a bijection over that range."""
    n = len(DIRECTION_POOL)
    directions = [direction_for(1, slot) for slot in range(n)]
    assert len(set(directions)) == n


def test_rotation_is_deterministic_given_generation_and_slot():
    assert direction_for(3, 2) == direction_for(3, 2)
    first_run = [direction_for(5, slot) for slot in range(len(DIRECTION_POOL))]
    second_run = [direction_for(5, slot) for slot in range(len(DIRECTION_POOL))]
    assert first_run == second_run


def test_rotation_does_not_depend_on_generation():
    """Rotation is slot-only (see direction_for's docstring) -- a fixed pool position stays stable
    across generations, so the "always distinct at population <= pool size" guarantee holds for
    every generation, not just one."""
    for slot in range(len(DIRECTION_POOL)):
        assert direction_for(1, slot) == direction_for(99, slot)


def test_rotation_wraps_around_pool_for_population_larger_than_pool():
    n = len(DIRECTION_POOL)
    assert direction_for(1, 0) == direction_for(1, n)
    assert direction_for(1, 3) == direction_for(1, 3 + n)


def test_contrarian_context_none_returns_bare_rotated_direction():
    assert direction_for(2, 0, contrarian_context=None) == DIRECTION_POOL[0]


def test_contrarian_context_appends_content_and_keeps_base_direction():
    base = DIRECTION_POOL[1]
    result = direction_for(4, 1, contrarian_context="a matched-filter BLS variant; an SES tweak.")
    assert result.startswith(base)
    assert "CONTRARIAN MODE" in result
    assert "generation 4" in result
    assert "a matched-filter BLS variant; an SES tweak." in result


# --- Phase 3: DIRECTION_POOL_AXES / normalize_approach_axis -------------------------------------


def test_direction_pool_axes_matches_pool_length_and_order():
    """DIRECTION_POOL_AXES must line up index-for-index with DIRECTION_POOL's own "AXIS: ..."
    prefixes -- entries 0-1 whitening (detrend), 2-3 template-bank (search), 4-5
    combination-statistic (combine), 6 per-event-veto (veto), 7 calibration (calibrate)."""
    assert len(DIRECTION_POOL_AXES) == len(DIRECTION_POOL)
    axis_by_prefix = {
        "AXIS: whitening": "detrend",
        "AXIS: template-bank": "search",
        "AXIS: combination-statistic": "combine",
        "AXIS: per-event-veto": "veto",
        "AXIS: calibration": "calibrate",
    }
    for entry, axis in zip(DIRECTION_POOL, DIRECTION_POOL_AXES, strict=True):
        prefix = entry.split("--", 1)[0].strip()
        assert axis_by_prefix[prefix] == axis


def test_normalize_approach_axis_canonical_names_round_trip():
    for axis in APPROACH_AXES:
        assert normalize_approach_axis(axis) == axis
        assert normalize_approach_axis(axis.upper()) == axis
        assert normalize_approach_axis(f"  {axis}.  ") == axis


def test_normalize_approach_axis_legacy_synonyms():
    assert normalize_approach_axis("whitening") == "detrend"
    assert normalize_approach_axis("Whitening") == "detrend"
    assert normalize_approach_axis("template-bank") == "search"
    assert normalize_approach_axis("template_bank") == "search"
    assert normalize_approach_axis("Template Bank") == "search"
    assert normalize_approach_axis("combination-statistic") == "combine"
    assert normalize_approach_axis("combination_statistic") == "combine"
    assert normalize_approach_axis("per-event-veto") == "veto"
    assert normalize_approach_axis("per_event_veto") == "veto"
    assert normalize_approach_axis("calibration") == "calibrate"
    assert normalize_approach_axis("Calibration!") == "calibrate"


def test_normalize_approach_axis_none_and_garbage_and_empty():
    assert normalize_approach_axis(None) == UNSPECIFIED_AXIS
    assert normalize_approach_axis("") == UNSPECIFIED_AXIS
    assert normalize_approach_axis("   ") == UNSPECIFIED_AXIS
    assert normalize_approach_axis("???") == UNSPECIFIED_AXIS
    assert normalize_approach_axis("frobnicate") == UNSPECIFIED_AXIS
    assert normalize_approach_axis("some rambling sentence about nothing") == UNSPECIFIED_AXIS


def test_contrarian_context_sourced_content_differs_across_calls():
    """Different contrarian_context strings must actually change the rendered instruction --
    guards against the append being silently ignored."""
    a = direction_for(4, 0, contrarian_context="idea A")
    b = direction_for(4, 0, contrarian_context="idea B")
    assert a != b
    assert "idea A" in a
    assert "idea B" in b
