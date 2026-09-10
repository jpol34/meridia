"""Box/top-hat matched-filter reference detector, scored by depth/depth_err SNR.

Built 2026-09-09 as one half of a controlled ablation measuring the actual open question behind
the (partially walked-back) "structural finding" that a box-search periodogram can't reach
TLS-competitive real-world false-alarm performance and that only shape-based goodness-of-fit can
close the gap. That claim was rejected as stated by this project's own measurement: a plain BLS
baseline (zero shape information) already landed at `scr_variant_far = 0.101` against a target of
q=0.10 in a live `reliability-check` run -- box-search CAN control real-world false-alarm rate. The
actual unmeasured question is RECALL at matched FAR: does a shape-based detector recover more
real/synthetic transits than a box detector, at the SAME false-alarm rate? See
`docs/ROADMAP.md`'s Phase 5.5 entry and `docs/shape_gof_ablation_2026-09-09.md` for the full
writeup.

This detector is the "plain box" side of that ablation -- what the system prompt already permits
at N>=2 (a top-hat/box search, no shape fit). Its detection statistic is a depth/depth_err SNR
(`astropy.timeseries.BoxLeastSquares.compute_stats`), deliberately NOT a chi-squared/goodness-of-
fit statistic -- that distinction is the entire point of the comparison against
`TrapezoidGOFDetector` (`trapezoid_gof.py`), which is otherwise built to the same
period-grid/pipeline-shape budget so the comparison isolates the shape-model + primary-statistic
choice, not incidental differences in search thoroughness.

`compute_stats`'s `"depth"` entry is a `(depth, depth_err)` tuple in the installed astropy version
(verified live, 2026-09-09, astropy 8.0.1) -- this module reads it that way rather than assuming a
separate `depth_err` dict key exists, per this project's own documented history of
`transitleastsquares`/astropy API-version surprises (see `tls_reference.py`'s `_depth_ppm` for the
analogous defensive-read pattern).

Quarantined the same way as `tls_like.py`/`tls_reference.py` (see `detectors/reference/__init__.py`):
never inserted into the archive except with `status="reference"`, never sampled as a parent, never
shown in a prompt. This module's source must never reach an LLM prompt.
"""

from __future__ import annotations

import time as time_module

import numpy as np
from astropy.timeseries import BoxLeastSquares

from meridia.detectors.base import Candidate, DetectionResult


def _is_alias(period: float, selected_period: float, tol: float = 0.02, max_order: int = 3) -> bool:
    """True if `period` is a near-duplicate or a low-order integer-ratio alias of an
    already-selected (stronger) peak -- identical dedup rule to `tls_like.py`'s `_is_alias`, so
    both detectors spend their fixed candidate budget on genuinely distinct period hypotheses
    rather than near-duplicates."""
    ratio = period / selected_period
    for n in range(1, max_order + 1):
        if abs(ratio - n) < tol * n or abs(ratio - 1.0 / n) < tol / n:
            return True
    return False


class BoxGOFDetector:
    """BLS box-search reference detector, scored by depth/depth_err SNR (not a GOF statistic).
    See module docstring for the ablation this exists to support."""

    name = "box_gof_reference"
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

        selected: list[dict] = []
        for idx in order:
            if len(selected) >= self.n_top_candidates:
                break
            period = float(result.period[idx])
            if any(_is_alias(period, s["period"]) for s in selected):
                continue
            selected.append(
                {
                    "period": period,
                    "t0": float(result.transit_time[idx]),
                    "duration": float(result.duration[idx]),
                    "depth": float(result.depth[idx]),
                    "power": float(result.power[idx]),
                }
            )

        scored: list[dict] = []
        for peak in selected:
            snr = 0.0
            depth_ppm: float | None = float(peak["depth"]) * 1e6
            try:
                stats = model.compute_stats(peak["period"], peak["duration"], peak["t0"])
                depth, depth_err = stats["depth"][0], stats["depth"][1]
                depth = float(depth)
                depth_err = float(depth_err)
                if np.isfinite(depth) and np.isfinite(depth_err) and depth_err > 0:
                    snr = max(depth / depth_err, 0.0)
                    depth_ppm = depth * 1e6
            except Exception:  # noqa: BLE001 -- a failed stats call is a zero-SNR peak, not a crash
                snr = 0.0
            scored.append({**peak, "score": snr, "depth_ppm": depth_ppm})

        scored.sort(key=lambda r: r["score"], reverse=True)
        candidates = [
            Candidate(
                period_days=r["period"],
                epoch_btjd=r["t0"],
                duration_days=r["duration"],
                depth_ppm=r["depth_ppm"],
                score=r["score"],
                rank=rank,
            )
            for rank, r in enumerate(scored, start=1)
        ]

        return DetectionResult(
            detector_name=self.name,
            detector_version=self.version,
            candidates=candidates,
            runtime_seconds=time_module.perf_counter() - start,
            metadata={
                "n_periods": self.n_periods,
                "min_period_days": self.min_period_days,
                "max_period_days": self.max_period_days,
                "statistic": "depth_over_depth_err_snr",
            },
        )
