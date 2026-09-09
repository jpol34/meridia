"""TLS-like reference detector: BLS-seeded period search + template refit of the top peaks.

**Demoted 2026-09-09** -- this is no longer docs/ENDPOINT.md's reference detector. That role now
belongs to `detectors/reference/tls_reference.py`, wrapping the REAL `transitleastsquares`
package. This module is RETAINED for two reasons: (1) provenance -- existing `archive`/
`reference_cache` rows from completed benchmark runs store `inspect.getsource(tls_like)`, and
deleting the module would orphan that source; (2) it remains genuinely useful as a fast
(~0.7s/star), in-budget, hand-rolled local sanity control, distinct from the real package's
~20s/call cost -- see `tests/test_tls_like.py`.

Originally built as a positive control for the F(q) measurement pipeline (Phase 5 of the
archive-selection redesign), when the real package was deliberately excluded from a per-candidate
time budget it was never designed for (see the "Do not import transitleastsquares" note below --
that constraint is FILE-SCOPED, about staying in-budget for a per-candidate comparison; it does
not apply project-wide, and the real package is now used, non-sandboxed, one-time, in
`tls_reference.py`). Deliberately NOT a full Transit Least Squares grid -- a whole-grid template
search does not fit the funnel's per-star time target. Instead: the standard astropy BLS scan
proposes peaks, and each surviving peak is (a) period-refined on a fine local BLS grid and (b)
re-scored by a smoothed-trapezoid transit fit whose Delta-chi-squared against a flat model is the
detection statistic. The refit both re-ranks peaks (a true transit fits the template far better
than a same-power noise dip, so a rank-3 BLS peak can become the top candidate) and yields scores
that are near zero on transit-free control curves, which is exactly what matched-FPR thresholding
rewards.

Interpretation contract, as a LOCAL sanity control (not the endpoint): this detector beating BLS
under F(q) is a quick pipeline sanity check; it failing indicts this hand-rolled reference, not
the metric. Its code must never reach an LLM prompt -- same quarantine as `tls_reference.py`, see
that module's docstring.

Allowed dependencies mirror the candidate sandbox allowlist (numpy/scipy/astropy) even though
this runs trusted and in-process -- the control is only an honest comparison if it plays by the
same rules. Do not import transitleastsquares INTO THIS FILE specifically -- it stays a pure
BLS/scipy approximation so its ~0.7s/star cost profile (and its role as an independent check on
the real-package reference) doesn't change.
"""

from __future__ import annotations

import time as time_module

import numpy as np
from astropy.timeseries import BoxLeastSquares
from scipy.optimize import least_squares

from meridia.detectors.base import Candidate, DetectionResult


def _smoothstep(x: np.ndarray) -> np.ndarray:
    """3x^2 - 2x^3 on [0, 1] -- a soft ingress/egress ramp whose curvature stands in for the
    rounded shoulders of a limb-darkened transit without any stellar parameters."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _transit_shape(phase_days: np.ndarray, duration_days: float, ingress_frac: float) -> np.ndarray:
    """Unit-depth smoothed trapezoid centered on phase 0. ingress_frac is the ingress (and
    egress) length as a fraction of the HALF-duration, in (0, 1]."""
    half = duration_days / 2.0
    tau = max(ingress_frac * half, 1e-6)
    ramp = (half - np.abs(phase_days)) / tau
    return _smoothstep(ramp)


class TLSLikeDetector:
    """BLS-seeded, template-refit reference detector (see module docstring)."""

    name = "tls_like_reference"
    version = "0.2.0"  # 0.2.0: robust per-event score (max-event-excluded delta-chi2, >=2 events)

    def __init__(
        self,
        min_period_days: float = 0.5,
        max_period_days: float = 15.0,
        n_periods: int = 5000,
        duration_days: tuple[float, ...] = tuple(np.linspace(0.05, 0.3, 10)),
        n_seed_peaks: int = 5,
        n_top_candidates: int = 5,
        fine_grid_points: int = 21,
        fit_window_durations: float = 2.0,
        max_fit_points: int = 600,
        soft_time_budget_seconds: float = 18.0,
    ) -> None:
        self.min_period_days = min_period_days
        self.max_period_days = max_period_days
        self.n_periods = n_periods
        self.duration_days = duration_days
        self.n_seed_peaks = n_seed_peaks
        self.n_top_candidates = n_top_candidates
        self.fine_grid_points = fine_grid_points
        self.fit_window_durations = fit_window_durations
        self.max_fit_points = max_fit_points
        self.soft_time_budget_seconds = soft_time_budget_seconds

    # ------------------------------------------------------------------ peak seeding

    def _seed_peaks(self, model: BoxLeastSquares) -> list[dict]:
        """Coarse BLS scan -> top peaks with near-duplicates and low-order integer-ratio
        aliases of already-selected (stronger) peaks suppressed, so the refit budget is spent
        on genuinely distinct period hypotheses. Harmonic recovery still works: if the true
        peak only shows at 2P, that alias is itself the strongest version and gets selected."""
        period_grid = np.linspace(self.min_period_days, self.max_period_days, self.n_periods)
        result = model.power(period_grid, list(self.duration_days))
        order = np.argsort(result.power)[::-1]

        selected: list[dict] = []
        for idx in order:
            if len(selected) >= self.n_seed_peaks:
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
        return selected

    def _refine_period(self, model: BoxLeastSquares, peak: dict) -> dict:
        """Fine local BLS scan around a coarse peak: +/- 1.5 coarse grid steps in period,
        durations bracketing the coarse best. Returns the peak dict updated in place-style."""
        coarse_step = (self.max_period_days - self.min_period_days) / max(1, self.n_periods - 1)
        lo = max(self.min_period_days, peak["period"] - 1.5 * coarse_step)
        hi = min(self.max_period_days, peak["period"] + 1.5 * coarse_step)
        fine_periods = np.linspace(lo, hi, self.fine_grid_points)
        durations = sorted({max(0.02, f * peak["duration"]) for f in (0.5, 0.75, 1.0, 1.25, 1.5)})
        result = model.power(fine_periods, durations)
        best = int(np.argmax(result.power))
        return {
            "period": float(result.period[best]),
            "t0": float(result.transit_time[best]),
            "duration": float(result.duration[best]),
            "depth": float(result.depth[best]),
            "power": float(result.power[best]),
        }

    # ------------------------------------------------------------------ template refit

    def _refit_peak(
        self,
        time: np.ndarray,
        flux: np.ndarray,
        weights_err: np.ndarray,
        peak: dict,
    ) -> dict | None:
        """Fit the smoothed trapezoid to the phase-folded window around the peak's transit and
        score it by sqrt(Delta chi^2) vs the flat model -- an SNR-like detection statistic
        (chi^2 difference of nested models scales as SNR^2). None if the window has too few
        points to say anything."""
        period, t0, dur = peak["period"], peak["t0"], peak["duration"]
        phase = (time - t0 + 0.5 * period) % period - 0.5 * period
        window = np.abs(phase) <= self.fit_window_durations * dur
        if window.sum() < 20:
            return None

        p = phase[window]
        f = flux[window]
        e = weights_err[window]
        # Orbit index of every window point -- kept unbinned for the per-event robustness term
        # in the score (binning the fold destroys event identity).
        event_idx = np.floor((time[window] - t0 + 0.5 * period) / period).astype(int)

        # Local normalization: the out-of-transit part of the window defines the continuum, so
        # slow trends the cleaner left behind don't masquerade as depth.
        oot = np.abs(p) > 0.75 * dur
        continuum = np.median(f[oot]) if oot.sum() >= 5 else np.median(f)
        if not np.isfinite(continuum) or continuum <= 0:
            return None
        f = f / continuum
        e = e / continuum

        # Fit on a binned fold for bounded cost; SCORE on the unbinned points, where per-event
        # identity survives.
        p_full, f_full, e_full = p, f, e
        if p.size > self.max_fit_points:
            f, p, e = _bin_folded(p, f, e, self.max_fit_points)

        depth0 = max(peak["depth"] / continuum, 1e-5)

        def residuals(theta: np.ndarray) -> np.ndarray:
            t0_shift, duration, depth, ingress = theta
            model_flux = 1.0 - depth * _transit_shape(p - t0_shift, duration, ingress)
            return (f - model_flux) / e

        theta0 = np.array([0.0, dur, depth0, 0.3])
        bounds = (
            np.array([-0.5 * dur, 0.25 * dur, 0.0, 0.05]),
            np.array([0.5 * dur, min(2.5 * dur, 1.2 * self.fit_window_durations * dur), 0.5, 1.0]),
        )
        theta0 = np.clip(theta0, bounds[0], bounds[1])
        try:
            fit = least_squares(residuals, theta0, bounds=bounds, method="trf", max_nfev=200)
        except Exception:  # noqa: BLE001 -- a failed fit is a scoreless peak, not a crash
            return None

        t0_shift, duration, depth, ingress = fit.x

        # Score on the UNBINNED window points, per orbit event. delta_e = each event's
        # chi^2(flat) - chi^2(trapezoid) contribution; the detection statistic drops the single
        # strongest event: a genuine N-event transit keeps (N-1)/N of its evidence, while a fit
        # feeding off one deep artifact/variability chunk (the dominant failure mode on
        # realization-0 control curves) keeps none. Fewer than 2 contributing events = score 0
        # (a periodic claim needs to repeat -- the TLS-spirited consistency requirement).
        model_full = 1.0 - depth * _transit_shape(p_full - t0_shift, duration, ingress)
        res_trap = ((f_full - model_full) / e_full) ** 2
        res_flat = ((f_full - 1.0) / e_full) ** 2
        contrib = res_flat - res_trap
        in_transit = np.abs(p_full - t0_shift) <= duration / 2.0
        score = 0.0
        if depth > 0 and in_transit.any():
            events = event_idx[in_transit]
            offset = events.min()
            per_event = np.bincount(events - offset, weights=contrib[in_transit])
            contributing = per_event[per_event > 0]
            if contributing.size >= 2:
                delta = max(float(per_event.sum() - per_event.max()), 0.0)
                score = float(np.sqrt(delta))
        return {
            "period": period,
            "t0": t0 + float(t0_shift),
            "duration": float(duration),
            "depth": float(depth),
            "score": score,
        }

    # ------------------------------------------------------------------ protocol entry point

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
            # Robust global scatter as the per-point uncertainty when errors are absent.
            resid = flux - np.median(flux)
            sigma = 1.4826 * np.median(np.abs(resid - np.median(resid)))
            err = np.full_like(np.asarray(flux, dtype=float), max(float(sigma), 1e-10))

        model = BoxLeastSquares(time, flux, dy=flux_err)
        peaks = self._seed_peaks(model)

        refined: list[dict] = []
        for peak in peaks:
            # Soft time budget: refits are ordered by BLS power, so if the star is expensive we
            # degrade to fewer refined peaks rather than blow the funnel's per-star target. The
            # un-refit BLS peaks still appear as candidates, scored 0 -- never above a real fit.
            if time_module.perf_counter() - start > self.soft_time_budget_seconds and refined:
                refined.append({**peak, "score": 0.0, "depth": peak["depth"], "t0": peak["t0"]})
                continue
            fine = self._refine_period(model, peak)
            fitted = self._refit_peak(time, flux, err, fine)
            refined.append(fitted if fitted is not None else {**fine, "score": 0.0})

        refined.sort(key=lambda r: r["score"], reverse=True)
        candidates = [
            Candidate(
                period_days=r["period"],
                epoch_btjd=r["t0"],
                duration_days=r["duration"],
                depth_ppm=float(r["depth"]) * 1e6,
                score=r["score"],
                rank=rank,
            )
            for rank, r in enumerate(refined[: self.n_top_candidates], start=1)
        ]

        return DetectionResult(
            detector_name=self.name,
            detector_version=self.version,
            candidates=candidates,
            runtime_seconds=time_module.perf_counter() - start,
            metadata={
                "n_seed_peaks": self.n_seed_peaks,
                "n_periods": self.n_periods,
                "min_period_days": self.min_period_days,
                "max_period_days": self.max_period_days,
            },
        )


def _is_alias(period: float, selected_period: float, tol: float = 0.02, max_order: int = 3) -> bool:
    """True if `period` is a near-duplicate or a low-order integer-ratio alias of an
    already-selected (stronger) peak."""
    ratio = period / selected_period
    for n in range(1, max_order + 1):
        if abs(ratio - n) < tol * n or abs(ratio - 1.0 / n) < tol / n:
            return True
    return False


def _bin_folded(
    phase: np.ndarray, flux: np.ndarray, err: np.ndarray, n_bins: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse-variance-weighted phase binning, so the refit cost is bounded by n_bins no
    matter how many cadences the window holds. Returns (flux, phase, err) for non-empty bins."""
    edges = np.linspace(phase.min(), phase.max(), n_bins + 1)
    idx = np.clip(np.digitize(phase, edges) - 1, 0, n_bins - 1)
    w = 1.0 / np.maximum(err, 1e-12) ** 2
    sum_w = np.bincount(idx, weights=w, minlength=n_bins)
    filled = sum_w > 0
    sum_wf = np.bincount(idx, weights=w * flux, minlength=n_bins)
    sum_wp = np.bincount(idx, weights=w * phase, minlength=n_bins)
    binned_flux = sum_wf[filled] / sum_w[filled]
    binned_phase = sum_wp[filled] / sum_w[filled]
    binned_err = 1.0 / np.sqrt(sum_w[filled])
    return binned_flux, binned_phase, binned_err
