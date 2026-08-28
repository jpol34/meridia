from __future__ import annotations

from datetime import UTC, datetime

from typer.testing import CliRunner

from meridia.cli.main import app
from meridia.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from meridia.data.splits import SplitName, SplitRatios
from meridia.evolution.carry_over import CarryOverReport
from meridia.evolution.store import EvolutionStore

runner = CliRunner()


def _manifest_path(tmp_path):
    entries = [
        DatasetStarEntry(
            tic_id="d0", sector=1, resolved_sector=1, split=SplitName.DEV, status="ok"
        ),
        DatasetStarEntry(
            tic_id="v0", sector=1, resolved_sector=1, split=SplitName.VALIDATION, status="ok"
        ),
    ]
    manifest = DatasetManifest(
        dataset_name="test",
        config_path="c.yaml",
        seed=1,
        split_ratios=SplitRatios(),
        created_at=datetime.now(UTC),
        entries=entries,
    )
    path = tmp_path / "manifest.json"
    manifest.save(path)
    return path


def test_carry_over_archive_survives_stdout_write_failure(tmp_path, monkeypatch):
    """Regression: carry_over_archive_cmd's `log=lambda m: typer.echo(m)` callback and its final
    summary_lines() echo loop both hit `ValueError: I/O operation on closed file` under a
    long-running redirected process this session (the same failure class already fixed in
    replay_candidate). Both must now go through the shared `_safe_echo` helper."""
    cache_dir = tmp_path / "cache"
    (cache_dir / "experiments").mkdir(parents=True)
    store = EvolutionStore(cache_dir / "experiments" / "evolve.db")
    store.init_schema()
    store.insert_run(
        "srcrun", "2026-01-01T00:00:00", 1, 1, "claude-sonnet-5", "smoke", 1, "mh", "fh"
    )
    store.close()

    manifest_path = _manifest_path(tmp_path)

    fake_report = CarryOverReport(
        from_scope_key="mh:fh:1",
        to_scope_key="mh2:fh2:1",
        entries_considered=1,
        available_slots=5,
        dry_run=False,
        results=[],
    )

    baseline_val_rows = [
        {
            "tic_id": "v0",
            "seed": 1,
            "case": "weak",
            "status": "not_recovered",
            "top_score": 3.0,
        },
    ] + [
        {
            "tic_id": "v0",
            "seed": 1 + 500_000 * i,
            "case": "control",
            "status": None,
            "top_score": 1.0 + 0.1 * i,
        }
        for i in range(8)
    ]
    monkeypatch.setattr(
        "meridia.evolution.loop.ensure_baseline_rows",
        lambda *a, **kw: (0.5, baseline_val_rows),
    )
    monkeypatch.setattr(
        "meridia.evolution.carry_over.carry_over_archive",
        lambda *a, **kw: fake_report,
    )

    import typer as typer_module

    real_echo = typer_module.echo

    def flaky_echo(message="", *a, **kw):
        # Mirrors the real incident: startup diagnostic output worked fine, then stdout closed
        # partway through the carry-over -- only fail the "Carrying from scope" banner and later,
        # not every echo in the process.
        if isinstance(message, str) and "Carrying from scope" in message:
            raise ValueError("I/O operation on closed file.")
        return real_echo(message, *a, **kw)

    monkeypatch.setattr("meridia.cli.main.typer.echo", flaky_echo)

    result = runner.invoke(
        app,
        [
            "carry-over-archive",
            "--from-run-id",
            "srcrun",
            "--cache-dir",
            str(cache_dir),
            "--dataset-manifest",
            str(manifest_path),
        ],
    )

    assert result.exit_code == 0, result.output
