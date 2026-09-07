from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, Field


class Candidate(BaseModel):
    """A single ranked transit candidate emitted by a detector."""

    period_days: float
    epoch_btjd: float
    duration_days: float
    depth_ppm: float | None = None
    # allow_inf_nan=False: a NaN/inf score must not reach np.quantile in fitness.py's threshold
    # computation (NaN poisons it silently; ±inf would corrupt tau_q). Rejected at construction
    # -- the single boundary every path (sandbox worker, in-process baseline, tests) goes
    # through -- so a bad score surfaces as a candidate-crash status, not a corrupted fitness
    # number. Sandbox callers that parse a worker's response back into a DetectionResult
    # (sandbox/pool.py, sandbox/runner.py) must catch the resulting ValidationError and convert
    # it to an error SandboxResult -- see those modules -- rather than let it escape into a
    # thread with no handler, which would leave that item's future unresolved forever.
    score: float = Field(allow_inf_nan=False)
    rank: int = Field(ge=1)


class DetectionResult(BaseModel):
    """Output of a detector run. The evaluator, not the detector, compares this
    to hidden ground truth."""

    detector_name: str
    detector_version: str
    candidates: list[Candidate]
    runtime_seconds: float
    metadata: dict = Field(default_factory=dict)


@runtime_checkable
class TransitDetector(Protocol):
    """Common interface implemented by the BLS baseline and, later, by
    LLM-generated candidate detectors."""

    name: str
    version: str

    def detect(
        self,
        time: np.ndarray,
        flux: np.ndarray,
        flux_err: np.ndarray | None = None,
    ) -> DetectionResult: ...
