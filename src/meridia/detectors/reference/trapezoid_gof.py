"""Trapezoid-template-bank reference detector, scored by delta-chi-squared improvement over a
flat (no-transit) null model -- the shape-based goodness-of-fit technique the system prompt
currently forbids as a candidate's PRIMARY detection statistic at N>=2.

Built 2026-09-09 as the other half of the controlled ablation described in `box_gof.py`'s module
docstring (read that first). This module exists specifically to MEASURE the technique's real
recall-at-matched-FAR benefit over a plain box search, as a hand-written, quarantined reference
detector -- not to expose the technique to the LLM. See `docs/ROADMAP.md`'s Phase 5.5 entry and
`docs/shape_gof_ablation_2026-09-09.md` for the full writeup and result.

Shape bank mirrors `llm/directions.py::DIRECTION_POOL`'s entry 2 (the "AXIS: template-bank" entry
that already describes this exact technique to the LLM as permitted -- varying "the ingress/egress
sharpness ... a box, or a trapezoid with a tunable ingress/egress width"): a small, fixed bank of
smoothed-trapezoid shapes at a few ingress/egress widths, NOT a continuously-fit shape parameter
and NOT a full stellar-limb-darkened transit model. For each candidate period/epoch (found via the
identical BLS coarse-grid search `BoxGOFDetector` uses, so the comparison isolates the shape-model
+ statistic choice, not search thoroughness), every bank shape's depth is fit by closed-form
weighted least squares (linear in depth for a fixed shape/duration/epoch -- no nonlinear optimizer,
keeping this comparable in sophistication to the plain-box side), and the shape with the largest
chi-squared improvement over the flat null wins. The winning shape's `sqrt(delta_chi2)` IS the
detection score -- this is deliberately the primary statistic, not a secondary re-ranking signal,
which is the actual axis under test.

Quarantined the same way as `tls_like.py`/`tls_reference.py`/`box_gof.py` (see
`detectors/reference/__init__.py`): never inserted into the archive except with
`status="reference"`, never sampled as a parent, never shown in a prompt. This module's source
must never reach an LLM prompt.
"""

from __future__ import annotations

import time as time_module

import numpy as np
from astropy.timeseries import BoxLeastSquares

from meridia.detectors.base import Candidate, DetectionResult

# A few trapezoid shapes at varying ingress/egress width, per DIRECTION_POOL entry 2 (see module
# docstring): near 0 is box-like (sharp shoulders), near 1.0 is a rounded/triangular profile.
# Deliberately a small FIXED bank (kept simple, not continuously fit) -- see module docstring.
_INGRESS_FRACTIONS: tuple[float, ...] = (0.15, 0.4, 0.7, 1.0)


def _is_alias(period: float, selected_period: float, tol: float = 0.02, max_order: int = 3) -> bool:
    """Identical dedup rule to `box_gof.py`/`tls_like.py`'s `_is_alias` -- see those modules."""
    ratio = period / selected_period
    for n in range(1, max_order + 1):
        if abs(ratio - n) < tol * n or abs(ratio - 1.0 / n) < tol / n:
            return True
    return False


def _smoothstep(x: np.ndarray) -> np.ndarray:
    """3x^2 - 2x^3 on [0, 1] -- same soft ramp as `tls_like.py`'s helper of the same name."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _trapezoid_shape(
    phase_days: np.ndarray, duration_days: float, ingress_frac: float
) -> np.ndarray:
    """Unit-depth smoothed trapezoid centered on phase 0, matching `tls_like.py`'s
    `_transit_shape` -- `ingress_frac` is the ingress (and egress) length as a fraction of the
    HALF-duration, in (0, 1]."""
    half = duration_days / 2.0
    tau = max(ingress_frac * half, 1e-6)
    ramp = (half - np.abs(phase_days)) / tau
    return _smoothstep(ramp)


def _best_shape_delta_chi2(
    time: np.ndarray,
    flux: np.ndarray,
    err: np.ndarray,
    period: float,
    t0: float,
    duration: float,
    fit_window_durations: float = 2.0,
) -> tuple[float, float, float] | None:
    """Fold the window around `(period, t0, duration)`, and for each bank shape fit depth by
    closed-form weighted least squares (the model is linear in depth for a fixed shape), scoring
    each shape by its chi-squared improvement over the flat (depth=0) null. Returns
    `(best_delta_chi2, best_depth, best_ingress_frac)` for the winning shape, or `None` if the
    window has too few points to say anything (mirrors `tls_like.py`'s `_refit_peak` threshold)."""
    phase = (time - t0 + 0.5 * period) % period - 0.5 * period
    window = np.abs(phase) <= fit_window_durations * duration
    if window.sum() < 20:
        return None

    p = phase[window]
    f = flux[window]
    e = err[window]

    oot = np.abs(p) > 0.75 * duration
    continuum = np.median(f[oot]) if oot.sum() >= 5 else np.median(f)
    if not np.isfinite(continuum) or continuum <= 0:
        return None
    f = f / continuum
    e = e / continuum
    w = 1.0 / np.maximum(e, 1e-12) ** 2

    resid_flat = f - 1.0
    chi2_flat = float(np.sum(w * resid_flat**2))

    best_delta = 0.0
    best_depth = 0.0
    best_ingress = _INGRESS_FRACTIONS[0]
    for ingress_frac in _INGRESS_FRACTIONS:
        shape = _trapezoid_shape(p, duration, ingress_frac)
        denom = float(np.sum(w * shape**2))
        if denom <= 0:
            continue
        # Closed-form weighted least squares for `depth` in `f = 1 - depth * shape`: minimizes
        # sum(w * (f - (1 - depth * shape))^2) = sum(w * (resid_flat + depth * shape)^2).
        depth = -float(np.sum(w * resid_flat * shape)) / denom
        depth = max(depth, 0.0)  # a transit is a dip, not a bump -- negative depth is not scored
        model_resid = resid_flat + depth * shape
        chi2_model = float(np.sum(w * model_resid**2))
        delta = chi2_flat - chi2_model
        if delta > best_delta:
            best_delta = delta
            best_depth = depth
            best_ingress = ingress_frac

    return best_delta, best_depth, best_ingress


class TrapezoidGOFDetector:
    """Trapezoid-template-bank reference detector, scored by delta-chi2 vs a flat null. See
    module docstring for the ablation this exists to support -- deliberately implements the
    technique the system prompt bans as a PRIMARY statistic at N>=2, as a hand-written quarantined
    control, not something ever shown to the LLM."""

    name = "trapezoid_gof_reference"
    version = "0.1.0"

    def __init__(
        self,
        min_period_days: float = 0.5,
        max_period_days: float = 15.0,
        n_periods: int = 5000,
        duration_days: tuple[float, ...] = tuple(np.linspace(0.05, 0.3, 10)),
        n_top_candidates: int = 5,
        fit_window_durations: float = 2.0,
    ) -> None:
        self.min_period_days = min_period_days
        self.max_period_days = max_period_days
        self.n_periods = n_periods
        self.duration_days = duration_days
        self.n_top_candidates = n_top_candidates
        self.fit_window_durations = fit_window_durations

    def detect(
        self,
        time: np.ndarray,
        flux: np.ndarray,
        flux_err: np.ndarray | None = None,
    ) -> DetectionResult:
        start = time_module.perf_counter()

        if flux_err is not None and np.all(np.isfinite(flux_err)) and np.all(flux_err > 0):
            err = flux_err.astype(float)
        else:
            resid = flux - np.median(flux)
            sigma = 1.4826 * np.median(np.abs(resid - np.median(resid)))
            err = np.full_like(np.asarray(flux, dtype=float), max(float(sigma), 1e-10))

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
                }
            )

        scored: list[dict] = []
        for peak in selected:
            fit = _best_shape_delta_chi2(
                time,
                flux,
                err,
                peak["period"],
                peak["t0"],
                peak["duration"],
                self.fit_window_durations,
            )
            if fit is None:
                scored.append({**peak, "score": 0.0, "depth_ppm": None, "ingress_frac": None})
                continue
            delta_chi2, depth, ingress_frac = fit
            score = float(np.sqrt(max(delta_chi2, 0.0)))
            scored.append(
                {
                    **peak,
                    "score": score,
                    "depth_ppm": float(depth) * 1e6,
                    "ingress_frac": ingress_frac,
                }
            )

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
                "statistic": "delta_chi2_vs_flat_null",
                "shape_bank_ingress_fractions": list(_INGRESS_FRACTIONS),
            },
        )
