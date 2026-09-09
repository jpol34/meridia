"""Pure flux transforms for Phase 4.3's DR25-style reliability check (docs/ROADMAP.md).

The check's whole point is to measure false-alarm behavior on REAL (never-injected) TESS light
curves under transformations that destroy any genuine transit signal while preserving realistic
noise character -- the classic Kepler DR25 "inverted transit search" / scrambled-order reliability
protocol. Everything here is a pure function of its inputs: no store access, no sandboxing, no
knowledge of any candidate/champion -- see evaluation/reliability_check.py for the orchestration
that calls this against a candidate's evaluated flux.

`invert_flux` is valid ONLY because `preprocessing/clean.py::clean_light_curve` always normalizes
its output flux to unit median (`lc_clean.normalize()`, confirmed by reading that module) --
`2.0 - flux` reflects the light curve around 1.0, turning a genuine dip (flux < 1) into a bump
(flux > 1) and vice versa, which is exactly the DR25 "inverted" reliability test: a detector tuned
to find dips should NOT fire as readily on the reflected curve, and if it does, that's a real
false-alarm signal this check exists to surface. This would silently produce nonsense on
non-unit-median input, which is why this module never accepts raw (uncleaned) flux.
"""

from __future__ import annotations

import warnings

import numpy as np

from meridia.evaluation.controls import scramble_control_flux

# Three distinct block-scramble patterns, each keyed to a different `block_days` -- picked to be
# realistic against a real TESS single-sector baseline (~27 days, with intra-sector gaps), so each
# variant actually produces multiple contiguous blocks to permute for a normal star (not the
# `scramble_control_flux` "fewer than 2 slices -> return unchanged" silent-identity trap this
# module explicitly guards against below). 1/2/3-day blocks all comfortably produce well over 2
# slices across a ~27-day baseline even with typical data-downlink gaps, while still being
# distinct enough from each other that the three permutations are not near-duplicates of one
# another.
_SCRAMBLE_BLOCK_DAYS: dict[str, float] = {
    "scrambled_scr1": 1.0,
    "scrambled_scr2": 2.0,
    "scrambled_scr3": 3.0,
}

# Disjoint seed strides so this module's scramble seeds never collide with
# evaluation/controls.py::control_realization_seeds' 500_000 stride (the live per-generation
# control-realization protocol) or with each other -- an accidental collision would silently
# correlate this check's "independent" realizations with the search-time control distribution.
_SCRAMBLE_SEED_STRIDE = 700_000

BATTERY_LABELS: tuple[str, ...] = (
    "identity",
    "inverted",
    "scrambled_scr1",
    "scrambled_scr2",
    "scrambled_scr3",
    "inverted_scrambled",
)


def invert_flux(flux: np.ndarray) -> np.ndarray:
    """Reflect `flux` about unit median: `2.0 - flux`. Valid only for output of
    `clean_light_curve` (median-normalized to ~1.0) -- see module docstring."""
    return 2.0 - np.asarray(flux, dtype=float)


def dr25_style_realizations(
    time: np.ndarray, flux: np.ndarray, tic_id: str, seed: int
) -> dict[str, np.ndarray]:
    """The fixed DR25-style reliability battery for one (star, seed): `{label: flux_array}` for
    every label in `BATTERY_LABELS`. Deterministic given (time, flux, tic_id, seed) -- pure
    function, no RNG beyond what `scramble_control_flux` derives internally from its own
    (seed, tic_id) inputs.

    `"identity"`: the real, unscrambled, un-inverted curve -- included for continuity/diagnostics,
    not itself a false-alarm-rate axis this check reports against.

    `"inverted"`: `invert_flux(flux)` -- the DR25 "inverted search" reliability test.

    `"scrambled_scr1"/"scr2"/"scr3"`: three independently block-scrambled realizations of the
    REAL (non-inverted) curve, at three different `block_days` (see `_SCRAMBLE_BLOCK_DAYS`) --
    this check's own local real-noise control distribution (evaluation/reliability_check.py
    derives a matched-FPR threshold from these three, not from any archive-stored value).

    `"inverted_scrambled"`: the inverted curve ALSO block-scrambled (scr1's block_days) -- the
    DR25 "inverted + scrambled" combined reliability test, the single hardest-to-game realization
    in the battery (destroys both the up/down polarity a real transit has and any coherent
    periodic structure).

    Guards against `scramble_control_flux`'s documented silent-identity behavior (returns the
    input unchanged when there are fewer than 2 contiguous blocks for a given `block_days`): warns
    loudly if a produced "scrambled" variant is bitwise identical to its un-scrambled source for
    this star, since a silently-unscrambled "control" realization would quietly collapse this
    check's local threshold derivation back onto un-permuted real curves."""
    flux = np.asarray(flux, dtype=float)
    inverted = invert_flux(flux)
    realizations: dict[str, np.ndarray] = {"identity": flux, "inverted": inverted}

    for i, (label, block_days) in enumerate(_SCRAMBLE_BLOCK_DAYS.items(), start=1):
        scramble_seed = seed + _SCRAMBLE_SEED_STRIDE * i
        scrambled = scramble_control_flux(time, flux, scramble_seed, tic_id, block_days=block_days)
        _warn_if_silently_identity(label, tic_id, flux, scrambled)
        realizations[label] = scrambled

    # inverted_scrambled: reuse scr1's block_days for the combined variant, at a seed disjoint
    # from every other realization in this battery (index 4 -- one past scr1/2/3's 1/2/3).
    inverted_scrambled_seed = seed + _SCRAMBLE_SEED_STRIDE * 4
    inverted_scrambled = scramble_control_flux(
        time,
        inverted,
        inverted_scrambled_seed,
        tic_id,
        block_days=_SCRAMBLE_BLOCK_DAYS["scrambled_scr1"],
    )
    _warn_if_silently_identity("inverted_scrambled", tic_id, inverted, inverted_scrambled)
    realizations["inverted_scrambled"] = inverted_scrambled

    return realizations


def _warn_if_silently_identity(
    label: str, tic_id: str, source: np.ndarray, scrambled: np.ndarray
) -> None:
    """See `dr25_style_realizations`'s docstring: the silent-identity hazard guard. Deliberately
    unconditional (no "only warn above N points" carve-out): a genuinely degenerate 0/1-point
    curve is trivially identical regardless of scrambling, but that's still exactly the situation
    where treating this "scrambled" realization as an independent control sample would be wrong
    -- a spurious warning on a truly trivial curve is cheap; silently missing the real hazard
    (a realistic star that landed in a single block) is the failure mode this exists to prevent."""
    if np.array_equal(scrambled, source):
        warnings.warn(
            f"reliability check: '{label}' realization for TIC {tic_id} is bitwise identical to "
            "its un-scrambled source -- scramble_control_flux likely found fewer than 2 blocks "
            "for this star's baseline/block_days (see evaluation/controls.py); this star's "
            f"'{label}' realization is silently NOT scrambled and should not be trusted as an "
            "independent control realization.",
            stacklevel=2,
        )
