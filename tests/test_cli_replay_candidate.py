from __future__ import annotations

import json
from datetime import UTC, datetime

from typer.testing import CliRunner

from meridia.cli.main import app
from meridia.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from meridia.data.splits import SplitName, SplitRatios
from meridia.evolution.funnel import CandidateFunnelResult
from meridia.evolution.store import EvolutionStore

runner = CliRunner()


def _manifest_path(tmp_path):
    entries = [
        DatasetStarEntry(
            tic_id=f"d{i}", sector=1, resolved_sector=1, split=SplitName.DEV, status="ok"
        )
        for i in range(2)
    ] + [
        DatasetStarEntry(
            tic_id=f"v{i}", sector=1, resolved_sector=1, split=SplitName.VALIDATION, status="ok"
        )
        for i in range(1)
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


def test_replay_candidate_help_mentions_result_json():
    result = runner.invoke(app, ["replay-candidate", "--help"])
    assert result.exit_code == 0
    assert "--result-json" in result.output
    assert "baseline pass ONLY" in result.output


def test_replay_candidate_errors_without_evolve_db(tmp_path):
    result = runner.invoke(app, ["replay-candidate", "193", "--cache-dir", str(tmp_path)])
    assert result.exit_code == 1
    assert "No evolve.db found" in result.output


def test_replay_candidate_writes_result_json(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    (cache_dir / "experiments").mkdir(parents=True)
    store = EvolutionStore(cache_dir / "experiments" / "evolve.db")
    store.init_schema()
    candidate_id = store.insert_candidate(1, None, "hyp", "def detect(): pass", "stage3")
    store.close()

    manifest_path = _manifest_path(tmp_path)

    fake_result = CandidateFunnelResult(
        stage_reached="stage3",
        passed=True,
        recall_by_case={},
        recall_score=0.5,
        error=None,
        runtime_exceeded=False,
        static_violations=[],
        stage3_raw_rows=[
            {"tic_id": "v0", "seed": 1, "case": "weak", "status": "exact", "score": 1.0},
            {
                "tic_id": "v0",
                "seed": 1,
                "case": "moderate",
                "status": "not_recovered",
                "score": 0.0,
            },
        ],
        stage_runtimes={"stage1": 1.0, "stage2": 2.0, "stage3": 3.0},
    )

    monkeypatch.setattr(
        "meridia.evolution.loop.ensure_baseline_rows",
        lambda *a, **kw: (
            0.5,
            [
                {
                    "tic_id": "v0",
                    "seed": 1,
                    "case": "weak",
                    "status": "not_recovered",
                    "score": 0.0,
                },
                {"tic_id": "v0", "seed": 1, "case": "moderate", "status": "exact", "score": 1.0},
            ],
        ),
    )
    monkeypatch.setattr("meridia.evolution.funnel.run_funnel", lambda *a, **kw: fake_result)

    result_json_path = tmp_path / "result.json"
    result = runner.invoke(
        app,
        [
            "replay-candidate",
            str(candidate_id),
            "--cache-dir",
            str(cache_dir),
            "--dataset-manifest",
            str(manifest_path),
            "--result-json",
            str(result_json_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert result_json_path.exists()
    payload = json.loads(result_json_path.read_text())
    assert payload["candidate_id"] == candidate_id
    assert payload["stage_reached"] == "stage3"
    assert payload["passed"] is True
    assert payload["stage_runtimes_seconds"] == {"stage1": 1.0, "stage2": 2.0, "stage3": 3.0}
    assert "funnel_wall_seconds" in payload
    assert "fitness_candidate" in payload
    assert "bootstrap" in payload


def test_replay_candidate_survives_stdout_write_failure(tmp_path, monkeypatch):
    """Regression: a real run this session hit `ValueError: I/O operation on closed file` from
    a plain typer.echo call under a long-running redirected/background process -- more than once,
    at different call sites -- and it aborted the whole command, discarding a completed run's
    result. Every echo in replay_candidate must be non-fatal (_safe_echo), same philosophy as
    evolve's on_progress (loop.py, PR #56)."""
    cache_dir = tmp_path / "cache"
    (cache_dir / "experiments").mkdir(parents=True)
    store = EvolutionStore(cache_dir / "experiments" / "evolve.db")
    store.init_schema()
    candidate_id = store.insert_candidate(1, None, "hyp", "def detect(): pass", "stage3")
    store.close()

    manifest_path = _manifest_path(tmp_path)

    fake_result = CandidateFunnelResult(
        stage_reached="stage3",
        passed=True,
        recall_by_case={},
        recall_score=0.5,
        error=None,
        runtime_exceeded=False,
        static_violations=[],
        stage3_raw_rows=[
            {"tic_id": "v0", "seed": 1, "case": "weak", "status": "exact", "score": 1.0},
        ],
        stage_runtimes={"stage1": 1.0, "stage2": 2.0, "stage3": 3.0},
    )

    monkeypatch.setattr(
        "meridia.evolution.loop.ensure_baseline_rows",
        lambda *a, **kw: (
            0.5,
            [{"tic_id": "v0", "seed": 1, "case": "weak", "status": "not_recovered", "score": 0.0}],
        ),
    )
    monkeypatch.setattr("meridia.evolution.funnel.run_funnel", lambda *a, **kw: fake_result)

    import typer as typer_module

    real_echo = typer_module.echo

    def flaky_echo(message="", *a, **kw):
        # Mirrors the real incident: output worked fine for a while (startup diagnostic, the
        # "Replaying candidate..." banner, per-evaluation progress lines), then stdout closed
        # mid-run and the "Stage reached" summary echo raised -- discarding an otherwise-complete
        # result. Only fail that specific later call, not every echo in the process.
        if isinstance(message, str) and "Stage reached" in message:
            raise ValueError("I/O operation on closed file.")
        return real_echo(message, *a, **kw)

    monkeypatch.setattr("meridia.cli.main.typer.echo", flaky_echo)

    result_json_path = tmp_path / "result.json"
    result = runner.invoke(
        app,
        [
            "replay-candidate",
            str(candidate_id),
            "--cache-dir",
            str(cache_dir),
            "--dataset-manifest",
            str(manifest_path),
            "--result-json",
            str(result_json_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert result_json_path.exists()
    payload = json.loads(result_json_path.read_text())
    assert payload["stage_reached"] == "stage3"
