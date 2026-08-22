from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PREPROCESSING_VERSION = "1.0.0"


@dataclass
class CleaningReport:
    version: str
    n_points_in: int
    n_points_out: int
    n_nan_removed: int
    n_sigma_clipped: int
    normalization: str


def clean_light_curve(
    lc, sigma: float = 5.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, CleaningReport]:
    """Clean and normalize a lightkurve LightCurve: drop NaNs, drop
    non-zero-quality cadences, sigma-clip outliers, normalize to unit median
    flux. Returns (time, flux, flux_err, report) as plain numpy arrays.
    """
    n_in = len(lc)

    lc_clean = lc.remove_nans()
    if "quality" in lc_clean.colnames:
        lc_clean = lc_clean[lc_clean["quality"] == 0]

    n_after_quality = len(lc_clean)
    n_nan_removed = n_in - n_after_quality

    lc_clean = lc_clean.remove_outliers(sigma=sigma)
    n_sigma_clipped = n_after_quality - len(lc_clean)

    lc_clean = lc_clean.normalize()

    report = CleaningReport(
        version=PREPROCESSING_VERSION,
        n_points_in=n_in,
        n_points_out=len(lc_clean),
        n_nan_removed=n_nan_removed,
        n_sigma_clipped=n_sigma_clipped,
        normalization="median",
    )

    time = np.asarray(lc_clean.time.value, dtype=float)
    flux = np.asarray(lc_clean.flux.value, dtype=float)
    if lc_clean.flux_err is not None:
        flux_err = np.asarray(lc_clean.flux_err.value, dtype=float)
    else:
        flux_err = None

    return time, flux, flux_err, report
