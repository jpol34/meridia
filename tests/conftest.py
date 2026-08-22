from __future__ import annotations

import os

# Typer's rich_utils.py hardcodes `FORCE_TERMINAL = True if getenv("GITHUB_ACTIONS") or
# getenv("FORCE_COLOR") or getenv("PY_COLORS") else None`, evaluated once at import time -- on a
# GitHub Actions runner (which always sets GITHUB_ACTIONS=true) this forces ANSI color codes into
# --help output even though CliRunner's captured stream is never a real terminal. Those codes can
# land in the middle of an option name (e.g. "dataset-config" -> "dataset\x1b[0m\x1b[36m-config"),
# breaking every `test_cli_*_smoke.py` substring assertion -- reproduced locally by simply setting
# GITHUB_ACTIONS=true, unrelated to terminal width. Must be popped before transitforge (and
# therefore typer) is imported anywhere, including by other conftest fixtures/plugins, since the
# `FORCE_TERMINAL` constant is fixed at typer.rich_utils's first import.
for _var in ("GITHUB_ACTIONS", "FORCE_COLOR", "PY_COLORS"):
    os.environ.pop(_var, None)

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
