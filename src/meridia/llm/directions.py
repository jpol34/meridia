"""Direction assignment -- Phase 2's per-sibling differentiation lever (docs/ROADMAP.md Phase
2.1; ~/.claude/plans/llm-mutation-loop-improvements.md's Phase 2a, "the primary, load-bearing
mechanism of Phase 2 -- the only one with a real diversity upside").

Archive parent sampling (archive.py::sample_parents) already biases every slot toward the SAME
top cluster via softmax(F/T); left alone, a generation's siblings differ only by whichever
(parent, inspiration) pair the softmax happened to draw, which converges hard once one lineage
pulls ahead. Direction assignment is the counterweight: every slot in a generation gets an
EXPLICIT instruction to work a specific, named axis of the design space, so siblings diverge even
when they share the same parent.

Rotation, not RNG (docs/phase1_plan_draft.md D6's determinism contract still applies, but this
specifically doesn't need a seeded draw at all): `direction_for` indexes `DIRECTION_POOL` by
`slot % len(DIRECTION_POOL)`. At the population sizes this project actually runs (3-8), that
means population <= len(DIRECTION_POOL) and every slot in one generation gets a DISTINCT
direction, guaranteed by construction rather than by a probabilistic argument. A population larger
than the pool wraps around (slot and slot + len(DIRECTION_POOL) share a direction) -- acceptable
because those two slots are already far apart in the fan-out and are very unlikely to share a
(parent, inspiration) pair too.

Axis coverage (5 axes, ~8 pool entries -- Phase 3's stagnation injection needs a well-defined
"underrepresented axis" to target, hence naming these explicitly rather than leaving them as
implicit variety): whitening (the per-event noise-normalization/detrending stage), template-bank
(the shapes and grid searched), combination-statistic (how per-event significances combine into
one periodic score), per-event-veto (N-aware consistency checks applied after detection), and
calibration (how the score is calibrated against the transit-free control distribution). These
mirror `llm/prompts.py::DOMAIN_SCIENCE_BLOCK`'s own content so a direction never asks for
something the system prompt hasn't also equipped the model to reason about, but deliberately never
names or describes the excluded reference detector's own limb-darkened-template/chi-squared-
landscape technique (docs/ENDPOINT.md's quarantine, D2 in the linked plan) -- see
`tests/test_llm_directions.py`'s content tripwire.
"""

from __future__ import annotations

import re

DIRECTION_POOL: tuple[str, ...] = (
    "AXIS: whitening -- Focus your hypothesis on the noise-normalization step of the single-event "
    "statistic itself: how you estimate local noise per cadence or segment (a robust MAD of "
    "nearby residuals, a per-cadence flux_err-weighted scheme, a rolling robust scale estimate) "
    "before converting a candidate dip into a sigma-like score. A better noise estimate here "
    "changes every downstream threshold without touching the search grid or the combination rule.",
    "AXIS: whitening -- Focus your hypothesis on the detrending/filtering stage that runs BEFORE "
    "any transit search: the window length and shape of the local trend estimator, how gaps are "
    "detected and segmented, and how aggressively the region right after a gap is downweighted. "
    "Leave the event-detection statistic and the combination rule alone -- the question here is "
    "what the search sees, not how it scores what it sees.",
    "AXIS: template-bank -- Focus your hypothesis on the bank of trial dip shapes searched at each "
    "period/duration, not just a single box (top-hat) template: vary the ingress/egress sharpness "
    "or the ratio of flat-bottom duration to total duration, and pick whichever shape in the bank "
    "best matches each candidate event. Keep the shapes simple and parametric (a box, or a "
    "trapezoid with a tunable ingress/egress width) rather than a full stellar-brightness transit "
    "model -- the goal is matching plausible transit SHAPES, not modeling the star's disk.",
    "AXIS: template-bank -- Focus your hypothesis on how the period/epoch/duration grid itself is "
    "built and refined: a coarse global grid followed by local refinement around the top few "
    "peaks, a duration grid whose spacing scales with trial period, or an adaptive grid that "
    "spends more resolution where per-event SES is already promising. The scoring statistic and "
    "detrending can stay as simple as the current baseline.",
    "AXIS: combination-statistic -- Focus your hypothesis on HOW per-event significances get "
    "combined into one periodic-candidate score: inverse-variance weighting, a robust "
    "(median-of-events or trimmed-mean) combination that resists one outlier event dominating the "
    "total, or a combination that explicitly rewards events with mutually consistent depth over "
    "events with merely high individual significance.",
    "AXIS: combination-statistic -- Focus your hypothesis on the FORM of the combination rule, not "
    "just its weights: a simple quadrature sum of per-event SES/N, a depth-weighted linear sum, or "
    "an explicit likelihood-ratio-style combination that treats each event as one piece of "
    "evidence toward a periodic signal versus the noise-only null. Different forms respond very "
    "differently at N=1-2 versus N>10 -- state which regime your choice is optimized for.",
    "AXIS: per-event-veto -- Focus your hypothesis on ONE specific N-aware consistency check "
    "applied AFTER a candidate is found: depth-consistency across events (does one event look "
    "systematically different from the rest, after accounting for its own measurement "
    "uncertainty?), a single-event-domination check (is nearly all the significance coming from "
    "one event?), or a nearby-comparable-feature check (is there an equally-plausible dip or bump "
    "elsewhere in the same star that isn't at the candidate period?). Make it correctly account "
    "for how few events N actually is -- a veto tuned for many transits will wrongly reject real "
    "few-transit planets.",
    "AXIS: calibration -- Focus your hypothesis on how the detection score is calibrated against "
    "the transit-free control distribution itself, independent of the search/combination "
    "machinery: a per-star adaptive threshold instead of one global constant, a check that the "
    "score distribution on control realizations is actually well-behaved (not multi-modal or "
    "dominated by a handful of outlier realizations) before trusting a quantile cut, or a "
    "rank-based rather than magnitude-based threshold. The evaluator always thresholds you against "
    "your OWN control scores, so a more honest calibration here can move recall at fixed "
    "false-positive rate even with an unchanged search.",
)


# Phase 3 (docs/ROADMAP.md 3.1): the pipeline-stage axis a candidate's <approach> self-declaration
# (llm/prompts.py::extract_approach) folds onto, independent of -- but deliberately named to line
# up with -- the design-space axes DIRECTION_POOL rotates over. "search" (not "template-bank") and
# "combine" (not "combination-statistic") are the Phase 3 canonical spellings; the mapping from the
# older axis names lives in `normalize_approach_axis` below so a legacy direction string or a model
# echoing DIRECTION_POOL's own "AXIS: ..." vocabulary both fold onto the same 5 buckets B1's grid
# novelty (archive.py::Archive._approach_axis) actually bins on.
APPROACH_AXES: tuple[str, ...] = ("detrend", "search", "combine", "veto", "calibrate")
UNSPECIFIED_AXIS = "unspecified"

# Parallel to DIRECTION_POOL, index-for-index: the canonical axis each pool entry works. Verified
# against DIRECTION_POOL's actual text (not assumed): entries 0-1 are "AXIS: whitening" (detrend),
# 2-3 "AXIS: template-bank" (search), 4-5 "AXIS: combination-statistic" (combine), 6 "AXIS:
# per-event-veto" (veto), 7 "AXIS: calibration" (calibrate).
DIRECTION_POOL_AXES: tuple[str, ...] = (
    "detrend",
    "detrend",
    "search",
    "search",
    "combine",
    "combine",
    "veto",
    "calibrate",
)

# Legacy axis-name spellings (the ones DIRECTION_POOL's own "AXIS: ..." prefixes use, and the ones
# a model might echo back from that vocabulary) folded onto the Phase 3 canonical names. Keys are
# post-normalization (lowercase, whitespace/underscores collapsed to a single hyphen) so both
# "template-bank" and "template_bank" match the one "template-bank" key.
_LEGACY_AXIS_SYNONYMS: dict[str, str] = {
    "whitening": "detrend",
    "template-bank": "search",
    "combination-statistic": "combine",
    "per-event-veto": "veto",
    "calibration": "calibrate",
}


def normalize_approach_axis(raw: str | None) -> str:
    """Fold a raw <approach> declaration to one of `APPROACH_AXES`, else `UNSPECIFIED_AXIS`.

    Case-insensitive, tolerant of surrounding whitespace/punctuation (internal runs of anything
    that isn't a letter or digit collapse to a single hyphen), and accepts the legacy axis-name
    synonyms in `_LEGACY_AXIS_SYNONYMS` (the vocabulary DIRECTION_POOL's own "AXIS: ..." prefixes
    use) in addition to the canonical Phase 3 names. Never raises -- an unknown, garbled, or
    absent/empty declaration is `UNSPECIFIED_AXIS`, never treated as a rejection (see
    llm/prompts.py::extract_approach's docstring: a missing/garbled approach tag must never
    invalidate an otherwise-good candidate)."""
    if raw is None:
        return UNSPECIFIED_AXIS
    cleaned = re.sub(r"[^a-z0-9]+", "-", raw.strip().lower()).strip("-")
    if not cleaned:
        return UNSPECIFIED_AXIS
    if cleaned in APPROACH_AXES:
        return cleaned
    if cleaned in _LEGACY_AXIS_SYNONYMS:
        return _LEGACY_AXIS_SYNONYMS[cleaned]
    return UNSPECIFIED_AXIS


def direction_for(generation: int, slot: int, contrarian_context: str | None = None) -> str:
    """Deterministic direction instruction for one (generation, slot) -- a pure function of its
    three arguments only (no store/archive read here; the caller resolves `contrarian_context`
    from archive state before calling, see `evolution/loop.py::_contrarian_context_from_archive`),
    per the determinism contract every Phase-2 choice must satisfy.

    Base case: rotates through `DIRECTION_POOL` by `slot % len(DIRECTION_POOL)` (see module
    docstring). `contrarian_context` (Phase 2.1's "contrarian instruction", firing every Nth
    generation per `PromptingConfig.contrarian_every_n_generations`): when supplied (a short,
    caller-built summary of what the archive's recently-accepted candidates already tried), it is
    APPENDED to the rotated direction rather than replacing it -- a contrarian generation still
    tells each slot which axis to work, it additionally tells them not to re-derive what the
    archive already has. `generation` is accepted (not just slot) purely so the appended text can
    name which generation triggered contrarian mode; it does not otherwise affect the rotation
    (rotation is slot-only, so a fixed direction pool position stays stable across generations,
    which is what makes "population <= len(DIRECTION_POOL) -> siblings always differ" true for
    every generation, not just generation 1)."""
    base = DIRECTION_POOL[slot % len(DIRECTION_POOL)]
    if contrarian_context is None:
        return base
    return (
        f"{base}\n\n"
        f"CONTRARIAN MODE (generation {generation}): the archive's recently-accepted hypotheses "
        f"already lean toward: {contrarian_context} Deliberately do NOT extend or refine any of "
        "those ideas this generation -- pick a genuinely different angle within the axis above, "
        "even if it looks less immediately promising than iterating on what's already working."
    )
