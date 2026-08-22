"""Tests for control-curve realizations (evaluation/controls.py + funnel wiring).

The load-bearing regression test here is `test_funnel_control_realizations_are_distinct`: the
original plan's naive control-seed fan-out was a no-op (control input never varied with seed, so
k "realizations" produced k byte-identical scores). These tests pin the corrected behavior --
scrambled realizations must actually reach the detector as different flux.
"""

from __future__ import annotations

import numpy as np
import pytest

from transitforge.data.dataset_manifest import DatasetManifest
from transitforge.detectors.base import Candidate, DetectionResult
from transitforge.evaluation.controls import control_realization_seeds, scramble_control_flux
from transitforge.evolution import funnel as fn_module
from transitforge.evolution.funnel import FunnelConfig, run_funnel
from transitforge.sandbox.runner import SandboxResult

from tests.test_funnel import _VALID_CANDIDATE_SOURCE, _manifest, _patch_data_layer


def test_scramble_preserves_values_changes_order():
    rng = np.random.default_rng(0)
    time = np.linspace(0.0, 10.0, 500)
    flux = rng.normal(1.0, 0.001, 500)

    scrambled = scramble_control_flux(time, flux, seed=7, tic_id="TIC1")
    assert len(scrambled) == len(flux)
    assert np.allclose(np.sort(scrambled), np.sort(flux))  # a permutation, nothing invented
    assert not np.array_equal(scrambled, flux)


def test_scramble_is_deterministic_and_varies_by_seed_and_star():
    time = np.linspace(0.0, 10.0, 500)
    flux = np.random.default_rng(1).normal(1.0, 0.001, 500)

    a = scramble_control_flux(time, flux, seed=7, tic_id="TIC1")
    assert np.array_equal(a, scramble_control_flux(time, flux, seed=7, tic_id="TIC1"))
    assert not np.array_equal(a, scramble_control_flux(time, flux, seed=8, tic_id="TIC1"))
    assert not np.array_equal(a, scramble_control_flux(time, flux, seed=7, tic_id="TIC2"))


def test_scramble_degenerate_inputs():
    # Shorter than one block -> nothing to permute; empty -> empty.
    time = np.linspace(0.0, 0.5, 10)
    flux = np.arange(10, dtype=float)
    assert np.array_equal(scramble_control_flux(time, flux, 1, "T"), flux)
    assert len(scramble_control_flux(np.array([]), np.array([]), 1, "T")) == 0


def test_control_realization_seeds():
    seeds = control_realization_seeds(42, 4)
    assert seeds == (42, 500_042, 1_000_042, 1_500_042)
    assert control_realization_seeds(42, 0) == (42,)  # floor of 1, identity always present


def test_funnel_control_realizations_are_distinct(monkeypatch, make_synthetic_light_curve):
    """Stage3 control rows must carry one row per control realization per star, with realization
    0 the identity and scrambled realizations producing genuinely different detector input --
    verified with an order-sensitive fake score, since a permutation preserves sums."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)

    def order_sensitive_sandbox(source, time, flux, flux_err, timeout_seconds):
        score = float(np.dot(np.asarray(flux), np.arange(len(flux))) % 1e9)
        candidate = Candidate(period_days=3.5, epoch_btjd=0.0, duration_days=0.1, depth_ppm=100.0,
                              score=score, rank=1)
        result = DetectionResult(detector_name="fake", detector_version="0.1", candidates=[candidate],
                                 runtime_seconds=0.0, metadata={})
        return SandboxResult(result, None, False, False, 0.01)

    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", order_sensitive_sandbox)

    manifest = _manifest(dev_ids=["D1", "D2", "D3"], validation_ids=["V1", "V2"])
    config = FunnelConfig(stage1_n_dev_stars=1, stage3_injection_seeds=2, stage3_control_seeds=4)

    result = run_funnel(_VALID_CANDIDATE_SOURCE, manifest, cache_dir=None, seed=42,
                        funnel_config=config, max_candidate_runtime_seconds=1e9,
                        champion_recall_score=None)

    control_rows = [r for r in result.stage3_raw_rows if r["case"] == "control"]
    by_star: dict[str, list[dict]] = {}
    for row in control_rows:
        by_star.setdefault(row["tic_id"], []).append(row)

    for tic_id, rows in by_star.items():
        assert len(rows) == 4, f"{tic_id}: expected one control row per realization"
        assert len({row["seed"] for row in rows}) == 4
        scores = [row["top_score"] for row in rows]
        # The fan-out no-op regression: identical scores across realizations means scrambling
        # never reached the detector.
        assert len(set(scores)) > 1, f"{tic_id}: control realizations produced identical scores"

    # Injected cases are untouched by the control dial: 2 injection seeds per star/case.
    weak_rows = [r for r in result.stage3_raw_rows if r["case"] == "weak" and r["tic_id"] == "V1"]
    assert len(weak_rows) == 2
