"""Phase 5.1-B: a frozen real-confirmed-planet test set, used to measure divergence between
synthetic-injection recall and real-planet recall (ROADMAP.md Phase 5.1) -- the check a
same-generator dev/val split cannot provide. This module defines the TYPE and LOADER only; the
actual ~50-100 star assembly (real TOI parameters, real cadence per star) is Phase 5.1-A, a
separate follow-up.

DELIBERATELY DECOUPLED from `DatasetManifest`/`SplitName` (data/dataset_manifest.py,
data/splits.py): `RealPlanetStar`/`RealPlanetSet` are a standalone type with no field added to
`DatasetStarEntry` and no new split/member added to `DatasetManifest`/`SplitName`. This matters
because `evolution/loop.py::_hash_manifest` serializes `DatasetManifest.model_dump_json(...)` as
the archive scope key that EVERY archive row, baseline cache, and champion-resume lookup is keyed
off of -- adding a field there would silently change that hash and orphan all existing rows with
no error, just empty results. Nothing in this module imports from or is imported by
`_hash_manifest`'s call graph; `tests/test_real_planet_set.py::test_construction_does_not_affect_hash_manifest`
asserts this holds, not just by omission.

Disjointness this module enforces at load time:
  1. `RealPlanetSet.open` and `.sealed` never share a TIC ID (enforced by the model itself, on
     construction -- see `RealPlanetSet`'s validator).
  2. The real-planet set's TIC IDs never overlap the loaded `DatasetManifest`'s DEV/VALIDATION/
     HOLDOUT stars (`assert_disjoint_from_manifest`) -- a confirmed-planet host that's ALSO a
     search/eval star would let a champion "recall" a planet it was implicitly tuned against.
  3. The real-planet set's TIC IDs never overlap the injection-universe star list
     (`assert_disjoint_from_injection_universe`) -- a confirmed-planet host inside the injection
     universe would break the "control = no transit" assumption several existing metrics
     (false_positive_rate, pAUC) rest on. There is no single canonical "injection universe"
     object anywhere in this codebase to import: `injection/inject.py`/`injection/sampling.py`
     inject into whatever star a caller hands them, and in practice that's always a
     `DatasetManifest`'s DEV/VALIDATION (or, at the holdout endpoint, HOLDOUT) stars -- so for a
     single dataset, check #2 already subsumes this. This check exists as a SEPARATE, explicit
     function (not folded into the loader unconditionally) for the stricter case: verifying
     against the union of every `configs/*_dataset.yaml` (`data/dataset_config.py::
     load_dataset_config`) a project maintainer cares about, not just the one manifest a given
     call site happens to have on hand. Callers that only have one manifest can pass its own TIC
     IDs and get the same effect as check #2; callers assembling a broader guarantee should pass
     the union of every dataset config's star list.

Sealed-subset access is gated behind `allow_sealed`, mirroring `evaluation/holdout.py`/
`cli/main.py`'s `--allow-holdout` precedent (default False; explicit opt-in required; refuses
with a clear message rather than silently returning nothing) -- `open` is the small, free-to-
iterate-on-during-development subset; `sealed` is the majority, held out so milestone scoring
against it stays a real signal instead of something implicitly tuned against over many dev
iterations."""

from __future__ import annotations

import json
from collections.abc import Iterable
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, model_validator

from meridia.data.dataset_manifest import DatasetManifest
from meridia.data.splits import SplitName


class Cadence(str, Enum):
    """TESS light-curve cadence. Explicit per-star, not assumed uniform: ROADMAP.md's
    "Confirmed facts about the current data regime" section found 12/150 (8%) of
    `datasets/smoke.json`'s stars are 20-second fast-cadence products (`a_fast` in their cache
    path, per `data/download.py`/`data/cache.py`), carrying ~5.5-6x the sample count of a normal
    2-minute-cadence star -- silently assuming 2-minute uniformly would misrepresent those
    stars' event counts/timeout budgets (see `evolution/timeout_scaling.py`)."""

    TWO_MINUTE = "2min"
    FAST_20S = "20s"


class RealPlanetStar(BaseModel):
    """One real, confirmed-planet TESS host star for Phase 5.1's real-planet validation set.
    Fields mirror what a real-data recall check needs: enough of the known transit ephemeris to
    score a detector's output against, plus cadence (see `Cadence`) since it is not uniform
    across this project's stars."""

    tic_id: str
    toi_id: str
    period_days: float
    epoch_btjd: float  # t0, BTJD (BJD - 2457000), matching this project's light-curve time base
    duration_hours: float
    depth_ppm: float
    n_observed_events: int
    cadence: Cadence


class RealPlanetSet(BaseModel):
    """A frozen real-confirmed-planet test set: `open` (small, free to iterate on during
    development) and `sealed` (majority, gated behind `allow_sealed` -- see module docstring).
    Standalone type -- see module docstring for why this must never gain a field referenced by
    `_hash_manifest` or be folded into `DatasetManifest`."""

    name: str
    description: str | None = None
    open: list[RealPlanetStar]
    sealed: list[RealPlanetStar]

    @model_validator(mode="after")
    def _open_sealed_disjoint(self) -> RealPlanetSet:
        open_ids = {s.tic_id for s in self.open}
        sealed_ids = {s.tic_id for s in self.sealed}
        overlap = open_ids & sealed_ids
        if overlap:
            raise ValueError(
                f"real-planet set {self.name!r}: 'open' and 'sealed' must be disjoint, but "
                f"share TIC ID(s): {sorted(overlap)}"
            )
        return self

    def all_tic_ids(self) -> set[str]:
        return {s.tic_id for s in self.open} | {s.tic_id for s in self.sealed}

    def open_stars(self) -> list[RealPlanetStar]:
        """Always accessible -- the small dev-iteration subset."""
        return list(self.open)

    def sealed_stars(self, allow_sealed: bool = False) -> list[RealPlanetStar]:
        """The held-out majority subset. Mirrors `evaluation/holdout.py`/`cli/main.py`'s
        `--allow-holdout` gate: refuses by default so milestone scoring against it can't be
        silently defeated by a call site that forgot the flag."""
        if not allow_sealed:
            raise PermissionError(
                "Refusing to return sealed real-planet stars without allow_sealed=True. This "
                "mirrors --allow-holdout: the sealed subset is held out so real-planet recall "
                "stays a real validation signal, not something implicitly tuned against."
            )
        return list(self.sealed)

    def all_stars(self, allow_sealed: bool = False) -> list[RealPlanetStar]:
        return self.open_stars() + self.sealed_stars(allow_sealed=allow_sealed)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))

    @classmethod
    def load_raw(cls, path: Path) -> RealPlanetSet:
        """Loads and validates open/sealed disjointness (via the model validator), but does NOT
        check disjointness against a `DatasetManifest` or the injection universe -- use
        `load_real_planet_set` for the full, guarded load."""
        return cls.model_validate(json.loads(Path(path).read_text()))


def assert_disjoint_from_manifest(
    real_planet_set: RealPlanetSet, manifest: DatasetManifest
) -> None:
    """Raises if any real-planet-set TIC ID also appears in `manifest`'s DEV/VALIDATION/HOLDOUT
    entries. See module docstring, check #2."""
    manifest_ids = {
        e.tic_id
        for e in manifest.entries
        if e.split in (SplitName.DEV, SplitName.VALIDATION, SplitName.HOLDOUT)
    }
    overlap = real_planet_set.all_tic_ids() & manifest_ids
    if overlap:
        raise ValueError(
            f"real-planet set {real_planet_set.name!r} overlaps dataset manifest "
            f"{manifest.dataset_name!r}'s DEV/VALIDATION/HOLDOUT stars: {sorted(overlap)}"
        )


def assert_disjoint_from_injection_universe(
    real_planet_set: RealPlanetSet, injection_universe_tic_ids: Iterable[str]
) -> None:
    """Raises if any real-planet-set TIC ID also appears in `injection_universe_tic_ids`. See
    module docstring, check #3, for what to pass here and why this is a separate explicit check
    rather than something the loader always runs."""
    overlap = real_planet_set.all_tic_ids() & set(injection_universe_tic_ids)
    if overlap:
        raise ValueError(
            f"real-planet set {real_planet_set.name!r} overlaps the injection-universe star "
            f"list: {sorted(overlap)}. A confirmed-planet host inside the injection universe "
            f"would break the 'control = no transit' assumption several metrics rest on."
        )


def load_real_planet_set(
    path: Path,
    manifest: DatasetManifest,
    injection_universe_tic_ids: Iterable[str] | None = None,
) -> RealPlanetSet:
    """Full guarded load: parses `path`, validates open/sealed disjointness (via the model
    itself), asserts disjointness from `manifest`'s DEV/VALIDATION/HOLDOUT stars, and -- if
    `injection_universe_tic_ids` is given -- asserts disjointness from that too (see module
    docstring, check #3, for why this is optional here and how to obtain a stricter universe than
    `manifest` alone provides). Raises `ValueError` on any violation; never returns a set that
    breaks these guarantees."""
    real_planet_set = RealPlanetSet.load_raw(path)
    assert_disjoint_from_manifest(real_planet_set, manifest)
    if injection_universe_tic_ids is not None:
        assert_disjoint_from_injection_universe(real_planet_set, injection_universe_tic_ids)
    return real_planet_set
