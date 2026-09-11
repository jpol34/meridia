from __future__ import annotations

from datetime import UTC

from typer.testing import CliRunner

from meridia.cli.main import app

runner = CliRunner()


def test_prepare_data_help():
    result = runner.invoke(app, ["prepare-data", "--help"])
    assert result.exit_code == 0
    assert "dataset-config" in result.output


def test_benchmark_baseline_help():
    result = runner.invoke(app, ["benchmark-baseline", "--help"])
    assert result.exit_code == 0
    assert "allow-holdout" in result.output


def test_evolve_help():
    result = runner.invoke(app, ["evolve", "--help"])
    assert result.exit_code == 0
    assert "generations" in result.output
    assert "population" in result.output
    assert "--resume" in result.output


def test_cli_resume_and_fresh_start_are_mutually_exclusive():
    result = runner.invoke(app, ["evolve", "--resume", "--fresh-start"])
    assert result.exit_code != 0
    assert "mutually exclusive" in result.output


# --- roadmap 6.0.4: benchmark-n-mix -----------------------------------------------------------


def test_benchmark_n_mix_help():
    result = runner.invoke(app, ["benchmark-n-mix", "--help"])
    assert result.exit_code == 0
    assert "--detector" in result.output
    assert "--base-seed" in result.output


def test_benchmark_n_mix_rejects_an_unknown_detector(tmp_path):
    result = runner.invoke(
        app, ["benchmark-n-mix", "--detector", "nonsense", "--cache-dir", str(tmp_path)]
    )
    assert result.exit_code != 0


def test_benchmark_n_mix_is_registered_alongside_gap_recall_impact():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "benchmark-n-mix" in result.output
    assert "gap-recall-impact" in result.output


def test_benchmark_n_mix_json_out_writes_a_valid_report(tmp_path, monkeypatch):
    """CLI-level smoke test for the `--json-out` flag added alongside RUN_MODE=benchmark-n-mix's
    Railway wiring: a cache hit should both print the text report (unchanged) AND write a JSON
    file whose shape matches `dataclasses.asdict(BenchmarkNMixReport)`.
    `build_coverage_lookup_for_rows` is monkeypatched to avoid needing a real FITS/star cache --
    this test is about the CLI plumbing
    (cache lookup -> report -> JSON serialization), not the gap-overlap computation itself (already
    covered by test_benchmark_n_mix.py against hand-built lookups)."""
    import json as json_module
    from datetime import datetime

    from meridia.data.dataset_manifest import DatasetManifest, DatasetStarEntry
    from meridia.data.splits import SplitName, SplitRatios
    from meridia.evolution import gap_recall_impact as gri_module
    from meridia.evolution.funnel import load_funnel_config
    from meridia.evolution.loop import _hash_funnel_config, _hash_manifest
    from meridia.evolution.store import EvolutionStore

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    manifest = DatasetManifest(
        dataset_name="unit-test",
        config_path="configs/dataset.smoke.yaml",
        seed=42,
        split_ratios=SplitRatios(dev=0.5, validation=0.5, holdout=0.0),
        created_at=datetime.now(UTC),
        entries=[
            DatasetStarEntry(
                tic_id="123",
                sector=1,
                resolved_sector=1,
                split=SplitName.VALIDATION,
                status="ok",
            )
        ],
    )
    manifest_path = cache_dir / "datasets" / "smoke.json"
    manifest.save(manifest_path)

    funnel_config_path = "configs/funnel.yaml"
    funnel_config = load_funnel_config(funnel_config_path)
    manifest_hash = _hash_manifest(manifest)
    funnel_config_hash = _hash_funnel_config(funnel_config)
    cache_key = f"{manifest_hash}:42:{funnel_config_hash}"

    val_raw_rows = [
        {
            "tic_id": "123",
            "sector": 1,
            "seed": 0,
            "case": "weak",
            "top_score": 5.0,
            "status": "exact",
            "injected_rp_rs": 0.025,
        },
        {
            "tic_id": "123",
            "sector": 1,
            "seed": 0,
            "case": "control",
            "top_score": 0.0,
            "status": "none",
        },
    ]

    store = EvolutionStore(cache_dir / "experiments" / "evolve.db")
    store.init_schema()
    store.insert_baseline_cache(
        cache_key, manifest_hash, 42, funnel_config_hash, 0.5, 0.5, val_raw_rows
    )
    store.close()

    monkeypatch.setattr(
        gri_module, "build_coverage_lookup_for_rows", lambda rows, cache_dir, **kw: {}
    )

    json_out_path = tmp_path / "report.json"
    result = runner.invoke(
        app,
        [
            "benchmark-n-mix",
            "--dataset-manifest",
            str(manifest_path),
            "--cache-dir",
            str(cache_dir),
            "--base-seed",
            "42",
            "--funnel-config",
            funnel_config_path,
            "--detector",
            "baseline",
            "--json-out",
            str(json_out_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "JSON report written to" in result.output
    assert json_out_path.exists()

    report = json_module.loads(json_out_path.read_text())
    assert report["detector_name"] == "baseline"
    assert report["seed"] == 42
    # Roadmap 6.0.8: single-basis report shape -- one "overall" key at the top level, not one per
    # basis (the old "nominal"/"gap_corrected" two-basis JSON shape is gone).
    assert "overall" in report
    assert "nominal" not in report and "gap_corrected" not in report
    assert report["overall"]["n_rows_total"] == 1  # only the "weak" row is in DISPLAY_CASES
