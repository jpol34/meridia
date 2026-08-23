from __future__ import annotations

from typer.testing import CliRunner

from transitforge.cli.main import app
from transitforge.evolution.store import EvolutionStore

runner = CliRunner()


def test_analyze_run_help():
    result = runner.invoke(app, ["analyze-run", "--help"])
    assert result.exit_code == 0
    assert "run-id" in result.output
    assert "budgets-config" in result.output


def test_analyze_run_errors_without_evolve_db(tmp_path):
    result = runner.invoke(app, ["analyze-run", "--cache-dir", str(tmp_path)])
    assert result.exit_code == 1
    assert "No evolve.db found" in result.output


def test_analyze_run_errors_without_budgets_config(tmp_path):
    db_dir = tmp_path / "experiments"
    db_dir.mkdir()
    store = EvolutionStore(db_dir / "evolve.db")
    store.init_schema()
    store.insert_run("run1", "2026-01-01T00:00:00", 1, 1, "claude-sonnet-5", "smoke", 1)
    store.close()

    result = runner.invoke(
        app,
        [
            "analyze-run",
            "--cache-dir",
            str(tmp_path),
            "--budgets-config",
            str(tmp_path / "nonexistent-budgets.yaml"),
        ],
    )
    assert result.exit_code == 1
    assert "No budgets config found" in result.output


def test_analyze_run_errors_without_any_runs(tmp_path):
    db_dir = tmp_path / "experiments"
    db_dir.mkdir()
    store = EvolutionStore(db_dir / "evolve.db")
    store.init_schema()
    store.close()

    result = runner.invoke(app, ["analyze-run", "--cache-dir", str(tmp_path)])
    assert result.exit_code == 1
    assert "No runs found" in result.output
