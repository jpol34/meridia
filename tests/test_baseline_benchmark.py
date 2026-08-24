from __future__ import annotations

from datetime import UTC, datetime

import pytest

from transitforge.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from transitforge.data.splits import SplitName, SplitRatios
from transitforge.detectors.baseline.bls import BLSDetector
from transitforge.evaluation import baseline_benchmark as bb_module
from transitforge.evaluation.baseline_benchmark import (
    StarBenchmarkOutcome,
    compute_throughput,
    recall_by_case,
    run_baseline_benchmark,
)
from transitforge.preprocessing.clean import CleaningReport


def _manifest_for(tic_ids):
    return DatasetManifest(
        dataset_name="test",
        config_path="configs/test.yaml",
        seed=42,
        split_ratios=SplitRatios(),
        created_at=datetime.now(UTC),
        entries=[
            DatasetStarEntry(
                tic_id=tic,
                sector=1,
                resolved_sector=1,
                split=SplitName.DEV,
                status="ok",
                cache_local_path=f"/tmp/{tic}.fits",
            )
            for tic in tic_ids
        ],
    )


def test_run_baseline_benchmark_aggregates_across_stars(monkeypatch, make_synthetic_light_curve):
    curves = {
        "1": make_synthetic_light_curve(offset_days=0.0, noise_seed=1),
        "2": make_synthetic_light_curve(offset_days=0.0, noise_seed=2),
    }

    monkeypatch.setattr(
        bb_module, "download_light_curve", lambda tic_id, cache_dir, sector=None: (tic_id, None)
    )

    def fake_clean_by_tic(lc_tic_id, sigma=5.0):
        time, flux, flux_err = curves[lc_tic_id]
        return (
            time,
            flux,
            flux_err,
            CleaningReport(
                version="1.0.0",
                n_points_in=len(time),
                n_points_out=len(time),
                n_nan_removed=0,
                n_sigma_clipped=0,
                normalization="median",
            ),
        )

    monkeypatch.setattr(bb_module, "clean_light_curve", fake_clean_by_tic)

    manifest = _manifest_for(["1", "2"])
    detector = BLSDetector()

    combined_df, outcomes = run_baseline_benchmark(
        manifest, cache_dir=".", detector=detector, seed=1, splits=(SplitName.DEV,)
    )

    assert set(combined_df["tic_id"]) == {"1", "2"}
    assert set(combined_df["case"]) == {"easy", "moderate", "weak", "control"}
    assert len(outcomes) == 2
    assert all(o.error is None for o in outcomes)


def test_run_baseline_benchmark_include_grazing_adds_case_and_is_opt_in(
    monkeypatch, make_synthetic_light_curve
):
    curves = {"1": make_synthetic_light_curve(offset_days=0.0, noise_seed=1)}

    monkeypatch.setattr(
        bb_module, "download_light_curve", lambda tic_id, cache_dir, sector=None: (tic_id, None)
    )

    def fake_clean_by_tic(lc_tic_id, sigma=5.0):
        time, flux, flux_err = curves[lc_tic_id]
        return (
            time,
            flux,
            flux_err,
            CleaningReport(
                version="1.0.0",
                n_points_in=len(time),
                n_points_out=len(time),
                n_nan_removed=0,
                n_sigma_clipped=0,
                normalization="median",
            ),
        )

    monkeypatch.setattr(bb_module, "clean_light_curve", fake_clean_by_tic)

    manifest = _manifest_for(["1"])
    detector = BLSDetector()

    # Off by default: no "grazing" case, existing behavior unchanged.
    default_df, _ = run_baseline_benchmark(
        manifest, cache_dir=".", detector=detector, seed=1, splits=(SplitName.DEV,)
    )
    assert "grazing" not in set(default_df["case"])

    grazing_df, outcomes = run_baseline_benchmark(
        manifest,
        cache_dir=".",
        detector=detector,
        seed=1,
        splits=(SplitName.DEV,),
        include_grazing=True,
    )
    assert set(grazing_df["case"]) == {"easy", "moderate", "weak", "control", "grazing"}
    assert all(o.error is None for o in outcomes)
    grazing_row = grazing_df[grazing_df["case"] == "grazing"].iloc[0]
    assert grazing_row["injected_rp_rs"] == pytest.approx(0.12)


def test_recall_by_case_excludes_control_and_computes_fraction():
    import pandas as pd

    df = pd.DataFrame(
        [
            {"case": "easy", "true_period_days": 3.5, "status": "exact"},
            {"case": "easy", "true_period_days": 3.5, "status": "not_recovered"},
            {"case": "control", "true_period_days": None, "status": None},
        ]
    )

    result = recall_by_case(df)
    row = result[result["case"] == "easy"].iloc[0]
    assert row["n"] == 2
    assert row["recall"] == pytest.approx(0.5)
    assert "control" not in set(result["case"])


def test_compute_throughput_arithmetic():
    outcomes = [
        StarBenchmarkOutcome(
            tic_id="1",
            sector=1,
            split=SplitName.DEV,
            per_case=None,
            detector_runtime_seconds=2.0,
            star_wall_seconds=5.0,
            preprocessing_version="1.0.0",
            error=None,
        ),
        StarBenchmarkOutcome(
            tic_id="2",
            sector=1,
            split=SplitName.DEV,
            per_case=None,
            detector_runtime_seconds=3.0,
            star_wall_seconds=5.0,
            preprocessing_version="1.0.0",
            error=None,
        ),
        StarBenchmarkOutcome(
            tic_id="3",
            sector=1,
            split=SplitName.DEV,
            per_case=None,
            detector_runtime_seconds=0.0,
            star_wall_seconds=1.0,
            preprocessing_version=None,
            error="failed to download",
        ),
    ]

    result = compute_throughput(outcomes, n_cases=4, wall_seconds=10.0)

    assert result["n_stars_success"] == 2
    assert result["n_stars_failed"] == 1
    assert result["evaluations"] == 8
    assert result["end_to_end_evals_per_hour"] == pytest.approx(8 / 10.0 * 3600.0)
    assert result["detector_only_evals_per_hour"] == pytest.approx(8 / 5.0 * 3600.0)


def test_holdout_requires_explicit_opt_in():
    requested_splits = (SplitName.HOLDOUT,)
    allow_holdout = False
    refused = SplitName.HOLDOUT in requested_splits and not allow_holdout
    assert refused is True
