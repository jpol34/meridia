"""Seed-dependent control-curve realizations for matched-FPR thresholding.

The control (no-injection) case historically fed the raw cleaned flux to the detector, so
evaluating it under k different "seeds" produced k byte-identical scores -- zero added
information for the F(q) threshold (caught in adversarial plan review). A real per-seed
realization has to actually change the flux while staying an honest signal-free curve.

Block scrambling does that: partition the light curve into contiguous ~1-day blocks and permute
the block order. Within-block structure (short-timescale red noise, the noise character a
detector's score must discriminate against) is preserved; any coherent periodic transit signal
spanning blocks is destroyed. This is the standard scrambling technique used for false-alarm
estimation in transit searches. Known, disclosed limitation: scrambling alters long-timescale
noise structure relative to the real unscrambled curve, so realization 0 is always the identity
(the genuine curve) and scrambled realizations supplement rather than replace it.
"""

from __future__ import annotations

import hashlib

import numpy as np

DEFAULT_BLOCK_DAYS = 1.0


def _scramble_rng_seed(seed: int, tic_id: str) -> int:
    """Deterministic per-(seed, star) RNG seed -- mixing in the tic_id so the same control seed
    doesn't apply a correlated permutation pattern across stars."""
    digest = hashlib.sha256(f"{seed}:{tic_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def scramble_control_flux(
    time: np.ndarray,
    flux: np.ndarray,
    seed: int,
    tic_id: str,
    block_days: float = DEFAULT_BLOCK_DAYS,
) -> np.ndarray:
    """Return a block-scrambled copy of `flux` (time array is untouched -- the scrambled flux
    values are re-laid onto the original time stamps, preserving the cadence pattern and gaps
    the detector actually sees). Pure function of its inputs. With fewer than 2 blocks the
    original flux is returned unchanged (nothing to permute)."""
    if len(time) == 0:
        return flux.copy()

    block_index = np.floor((time - time[0]) / block_days).astype(int)
    # Consecutive runs of equal block_index -> contiguous slices (robust to gaps: an empty block
    # simply never appears as a run).
    boundaries = np.flatnonzero(np.diff(block_index)) + 1
    slices = np.split(np.arange(len(time)), boundaries)
    if len(slices) < 2:
        return flux.copy()

    rng = np.random.default_rng(_scramble_rng_seed(seed, tic_id))
    order = rng.permutation(len(slices))
    scrambled_values = np.concatenate([flux[slices[i]] for i in order])
    # Blocks have unequal lengths, so concatenation order defines the new layout; total length
    # is preserved exactly.
    return scrambled_values


def control_realization_seeds(base_seed: int, n_realizations: int) -> tuple[int, ...]:
    """The deterministic control-seed list: realization 0 is the ambient seed and is evaluated
    as the identity (the real, unscrambled curve -- continuity with all pre-existing control
    rows); realizations 1..n-1 are scrambled. The 500_000 stride keeps these disjoint from the
    stage3 injection seeds (seed + 1000*i)."""
    return tuple(base_seed + 500_000 * i for i in range(max(1, n_realizations)))


def real_far_realization_seeds(base_seed: int) -> tuple[int, int]:
    """Phase 5.5-F's two real-noise false-alarm realization seeds: index 0 -> `"inverted"`,
    index 1 -> `"inverted_scrambled"`.

    Why two DISTINCT seeds rather than one seed for both realizations. The funnel's resume
    dedup key (`_run_stage`'s `completed_rows`) and the store's unique index on
    `evaluation_events` are both `(tic_id, case_label, seed)`. Both realizations live under the
    single case label `"real_far"`, so sharing a seed would make them collide on that key: a
    `--resume` would treat one realization's stored row as satisfying both, permanently halving
    the axis to 20 rows and silently biasing `far_real` toward whichever transform happened to be
    persisted first. Distinct seeds make the two rows distinguishable at every layer.

    The 900_000 stride is registered in evaluation/reliability_transforms.py's seed-stride
    registry alongside control's 500_000 and the reliability battery's 700_000 -- see that
    comment block for the disjointness argument. Keep the registry, not just this docstring, in
    sync if this ever changes."""
    return (base_seed + 900_000, base_seed + 1_800_000)
