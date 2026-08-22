from __future__ import annotations

import os

import numpy as np
import pytest

# Typer/rich wrap --help output to the detected terminal width, which defaults to 80 columns on a
# CI runner with no real TTY -- narrow enough that option names like "dataset-config" or
# "funnel-config" get wrapped onto a line break, breaking every `test_cli_*_smoke.py` substring
# assertion (they passed locally only because interactive terminals here are wider). Force a wide
# width for the whole test session so --help output stays on one line regardless of environment.
os.environ["COLUMNS"] = "200"


@pytest.fixture
def synthetic_light_curve():
    """A purely synthetic (no network) flat light curve with Gaussian noise,
    resembling a ~27-day TESS 2-minute-cadence sector."""
    rng = np.random.default_rng(1234)
    time = np.arange(0.0, 27.0, 2.0 / 60.0 / 24.0)  # 2-minute cadence, days
    flux = np.ones_like(time) + rng.normal(0.0, 0.0005, size=time.size)
    flux_err = np.full_like(time, 0.0005)
    return time, flux, flux_err


@pytest.fixture
def make_synthetic_light_curve():
    """Factory fixture producing several distinct, deterministic, no-network synthetic light
    curves (e.g. for multi-star dataset/aggregation tests)."""

    def _make(offset_days: float = 0.0, noise_seed: int = 1234):
        rng = np.random.default_rng(noise_seed)
        time = offset_days + np.arange(0.0, 27.0, 2.0 / 60.0 / 24.0)
        flux = np.ones_like(time) + rng.normal(0.0, 0.0005, size=time.size)
        flux_err = np.full_like(time, 0.0005)
        return time, flux, flux_err

    return _make
