from __future__ import annotations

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
