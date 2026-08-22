from __future__ import annotations

from typer.testing import CliRunner

from transitforge.cli.main import app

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
