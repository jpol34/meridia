from __future__ import annotations

import hashlib
from enum import Enum

from pydantic import BaseModel, model_validator


class SplitName(str, Enum):
    DEV = "dev"
    VALIDATION = "validation"
    HOLDOUT = "holdout"


class SplitRatios(BaseModel):
    dev: float = 0.5
    validation: float = 0.25
    holdout: float = 0.25

    @model_validator(mode="after")
    def _sums_to_one(self) -> "SplitRatios":
        total = self.dev + self.validation + self.holdout
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split ratios must sum to 1.0, got {total}")
        return self


def _split_fraction(tic_id: str, seed: int) -> float:
    """Deterministic float in [0, 1) from (seed, tic_id). Uses sha256 rather than Python's
    salted `hash()` so the assignment is reproducible across runs/machines."""
    digest = hashlib.sha256(f"{seed}:{tic_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def assign_split(tic_id: str, seed: int, ratios: SplitRatios = SplitRatios()) -> SplitName:
    """Assign a star to a split as a pure function of (tic_id, seed) -- independent of dataset
    order/size/composition, so a star's split stays stable across dataset generations sharing
    the same seed."""
    frac = _split_fraction(tic_id, seed)
    if frac < ratios.dev:
        return SplitName.DEV
    if frac < ratios.dev + ratios.validation:
        return SplitName.VALIDATION
    return SplitName.HOLDOUT
