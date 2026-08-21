from __future__ import annotations

import time as time_module

import numpy as np
from astropy.timeseries import BoxLeastSquares

from transitforge.detectors.base import Candidate, DetectionResult


class BLSDetector:
    """Conventional Box Least Squares baseline detector."""

    name = "astropy_bls_baseline"
    version = "0.1.0"

    def __init__(
        self,
        min_period_days: float = 0.5,
        max_period_days: float = 15.0,
        n_periods: int = 5000,
        duration_days: tuple[float, ...] = tuple(np.linspace(0.05, 0.3, 10)),
        n_top_candidates: int = 5,
    ) -> None:
        self.min_period_days = min_period_days
        self.max_period_days = max_period_days
        self.n_periods = n_periods
        self.duration_days = duration_days
        self.n_top_candidates = n_top_candidates

    def detect(
        self,
        time: np.ndarray,
        flux: np.ndarray,
        flux_err: np.ndarray | None = None,
    ) -> DetectionResult:
        start = time_module.perf_counter()

        model = BoxLeastSquares(time, flux, dy=flux_err)
        period_grid = np.linspace(self.min_period_days, self.max_period_days, self.n_periods)
        result = model.power(period_grid, list(self.duration_days))

        order = np.argsort(result.power)[::-1]
        top_idx = order[: self.n_top_candidates]

        candidates = []
        for rank, idx in enumerate(top_idx, start=1):
            candidates.append(
                Candidate(
                    period_days=float(result.period[idx]),
                    epoch_btjd=float(result.transit_time[idx]),
                    duration_days=float(result.duration[idx]),
                    depth_ppm=float(result.depth[idx] * 1e6),
                    score=float(result.power[idx]),
                    rank=rank,
                )
            )

        runtime_seconds = time_module.perf_counter() - start

        return DetectionResult(
            detector_name=self.name,
            detector_version=self.version,
            candidates=candidates,
            runtime_seconds=runtime_seconds,
            metadata={
                "min_period_days": self.min_period_days,
                "max_period_days": self.max_period_days,
                "n_periods": self.n_periods,
            },
        )
