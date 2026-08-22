from __future__ import annotations

from typer.testing import CliRunner

from transitforge.cli.main import app

runner = CliRunner()


def test_watch_help():
    result = runner.invoke(app, ["watch", "--help"])
    assert result.exit_code == 0
    assert "funnel-config" in result.output
    assert "max-concurrent-candidates" in result.output
    assert "interval" in result.output


def test_watch_errors_without_evolve_db(tmp_path):
    result = runner.invoke(app, ["watch", "--cache-dir", str(tmp_path)])
    assert result.exit_code == 1
    assert "No evolve.db found" in result.output
